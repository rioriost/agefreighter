package cosmos

import (
	"context"
	"fmt"
	"net/http"
	"sync"
	"sync/atomic"

	"github.com/Azure/azure-sdk-for-go/sdk/azcore/policy"
	"github.com/Azure/azure-sdk-for-go/sdk/azcore/runtime"
	"github.com/Azure/azure-sdk-for-go/sdk/azidentity"
	"github.com/Azure/azure-sdk-for-go/sdk/data/azcosmos"
)

type sdkPrefetchParam struct {
	name  string
	value string
}

type sdkPrefetchKey struct {
	container                string
	query                    string
	params                   [4]sdkPrefetchParam
	paramCount               int
	pageSizeHint             int32
	continuationTokenLimitKB int32
	continuationToken        string
}

type sdkPrefetchResult struct {
	page Page
	err  error
}

const maxPrefetchAhead = 8

// SDKQueryClient adapts the Azure Cosmos DB Go SDK (azcosmos) to the
// QueryClient abstraction used by Iterator. It authenticates exclusively
// with azidentity.DefaultAzureCredential, reuses a single client/database
// across an entire source, and caches container clients so repeated
// mappings against the same container do not re-resolve them.
type SDKQueryClient struct {
	client          *azcosmos.Client
	database        *azcosmos.DatabaseClient
	mu              sync.Mutex
	containers      map[string]*azcosmos.ContainerClient
	throttled       *int64
	prefetch        map[sdkPrefetchKey]chan sdkPrefetchResult
	activeWG        sync.WaitGroup
	queryItemsPager func(containerClient *azcosmos.ContainerClient, query string, options *azcosmos.QueryOptions) *runtime.Pager[azcosmos.QueryItemsResponse]
}

// NewSDKQueryClient builds a production QueryClient for the given account
// endpoint and database. It installs a per-retry azcore policy that counts
// HTTP 429 (throttling) responses without recording or logging any request
// or response headers, exposed later via ThrottledRequests.
func NewSDKQueryClient(ctx context.Context, endpoint, database string) (*SDKQueryClient, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	credential, err := azidentity.NewDefaultAzureCredential(nil)
	if err != nil {
		return nil, fmt.Errorf("create Cosmos default Azure credential: %w", err)
	}
	throttled := new(int64)
	options := &azcosmos.ClientOptions{
		ClientOptions: policy.ClientOptions{
			PerRetryPolicies: []policy.Policy{&throttlePolicy{counter: throttled}},
		},
	}
	client, err := azcosmos.NewClient(endpoint, credential, options)
	if err != nil {
		return nil, fmt.Errorf("create Cosmos client: %w", err)
	}
	databaseClient, err := client.NewDatabase(database)
	if err != nil {
		return nil, fmt.Errorf("open Cosmos database: %w", err)
	}
	return &SDKQueryClient{
		client:     client,
		database:   databaseClient,
		containers: make(map[string]*azcosmos.ContainerClient),
		throttled:  throttled,
	}, nil
}

// ThrottledRequests implements ThrottleObserver.
func (client *SDKQueryClient) ThrottledRequests() int64 {
	return atomic.LoadInt64(client.throttled)
}

// Close implements Closer. It releases the underlying azcosmos.Client and
// is safe to call more than once.
func (client *SDKQueryClient) Close() error {
	client.mu.Lock()
	client.prefetch = nil
	client.mu.Unlock()
	client.activeWG.Wait()
	client.client.Close()
	return nil
}

func makePrefetchKey(container, query string, parameters []Parameter, options QueryOptions, continuation string) (sdkPrefetchKey, bool) {
	if len(parameters) > len(sdkPrefetchKey{}.params) || continuation == "" || options.PageSizeHint <= 1 {
		return sdkPrefetchKey{}, false
	}
	key := sdkPrefetchKey{
		container:                container,
		query:                    query,
		paramCount:               len(parameters),
		pageSizeHint:             options.PageSizeHint,
		continuationTokenLimitKB: options.ContinuationTokenLimitKB,
		continuationToken:        continuation,
	}
	for i, param := range parameters {
		val, ok := param.Value.(string)
		if !ok {
			return sdkPrefetchKey{}, false
		}
		key.params[i] = sdkPrefetchParam{name: param.Name, value: val}
	}
	return key, true
}

func (client *SDKQueryClient) takePrefetch(key sdkPrefetchKey) chan sdkPrefetchResult {
	client.mu.Lock()
	defer client.mu.Unlock()
	if client.prefetch == nil {
		return nil
	}
	if ch, ok := client.prefetch[key]; ok {
		delete(client.prefetch, key)
		return ch
	}
	return nil
}

func (client *SDKQueryClient) startPrefetch(
	ctx context.Context,
	containerClient *azcosmos.ContainerClient,
	container string,
	query string,
	parameters []Parameter,
	azParameters []azcosmos.QueryParameter,
	options QueryOptions,
	continuation string,
) {
	key, ok := makePrefetchKey(container, query, parameters, options, continuation)
	if !ok {
		return
	}
	client.mu.Lock()
	if client.prefetch == nil {
		client.prefetch = make(map[sdkPrefetchKey]chan sdkPrefetchResult, maxPrefetchAhead)
	}
	if _, exists := client.prefetch[key]; exists || len(client.prefetch) >= maxPrefetchAhead {
		client.mu.Unlock()
		return
	}
	ch := make(chan sdkPrefetchResult, 1)
	client.prefetch[key] = ch
	client.activeWG.Add(1)
	client.mu.Unlock()

	go func() {
		defer client.activeWG.Done()
		curToken := continuation
		curCh := ch
		for step := 0; step < maxPrefetchAhead; step++ {
			token := curToken
			qOpts := &azcosmos.QueryOptions{
				PageSizeHint:                       options.PageSizeHint,
				QueryParameters:                    azParameters,
				ResponseContinuationTokenLimitInKB: options.ContinuationTokenLimitKB,
				ContinuationToken:                  &token,
			}
			var pager *runtime.Pager[azcosmos.QueryItemsResponse]
			if client.queryItemsPager != nil {
				pager = client.queryItemsPager(containerClient, query, qOpts)
			} else {
				pager = containerClient.NewQueryItemsPager(query, azcosmos.NewPartitionKey(), qOpts)
			}
			response, err := pager.NextPage(ctx)
			if err != nil {
				curCh <- sdkPrefetchResult{err: err}
				return
			}
			page := Page{
				Items:              response.Items,
				RequestCharge:      float64(response.RequestCharge),
				FailedRequestCount: response.Diagnostics.FailedRequestCount(),
			}
			var nextCh chan sdkPrefetchResult
			var nextToken string
			if response.ContinuationToken != nil && *response.ContinuationToken != "" {
				page.ContinuationToken = *response.ContinuationToken
				page.HasContinuation = true
				if step+1 < maxPrefetchAhead {
					if nextKey, ok := makePrefetchKey(container, query, parameters, options, page.ContinuationToken); ok {
						client.mu.Lock()
						if client.prefetch != nil && len(client.prefetch) < maxPrefetchAhead {
							if _, exists := client.prefetch[nextKey]; !exists {
								nextCh = make(chan sdkPrefetchResult, 1)
								client.prefetch[nextKey] = nextCh
								nextToken = page.ContinuationToken
							}
						}
						client.mu.Unlock()
					}
				}
			}
			curCh <- sdkPrefetchResult{page: page}
			if nextCh == nil {
				return
			}
			curToken = nextToken
			curCh = nextCh
		}
	}()
}

func (client *SDKQueryClient) container(name string) (*azcosmos.ContainerClient, error) {
	client.mu.Lock()
	defer client.mu.Unlock()
	if existing, ok := client.containers[name]; ok {
		return existing, nil
	}
	created, err := client.database.NewContainer(name)
	if err != nil {
		return nil, fmt.Errorf("open Cosmos container: %w", err)
	}
	client.containers[name] = created
	return created, nil
}

// NewQueryPager implements QueryClient. Queries always run cross-partition
// via azcosmos.NewPartitionKey().
func (client *SDKQueryClient) NewQueryPager(
	container string,
	query string,
	parameters []Parameter,
	options QueryOptions,
) (Pager, error) {
	containerClient, err := client.container(container)
	if err != nil {
		return nil, err
	}
	azParameters := make([]azcosmos.QueryParameter, len(parameters))
	for index, parameter := range parameters {
		azParameters[index] = azcosmos.QueryParameter{Name: parameter.Name, Value: parameter.Value}
	}
	queryOptions := &azcosmos.QueryOptions{
		PageSizeHint:                       options.PageSizeHint,
		QueryParameters:                    azParameters,
		ResponseContinuationTokenLimitInKB: options.ContinuationTokenLimitKB,
	}
	if options.HasContinuationToken {
		token := options.ContinuationToken
		queryOptions.ContinuationToken = &token
	}
	pager := containerClient.NewQueryItemsPager(query, azcosmos.NewPartitionKey(), queryOptions)
	var prefetched chan sdkPrefetchResult
	if options.HasContinuationToken {
		if key, ok := makePrefetchKey(container, query, parameters, options, options.ContinuationToken); ok {
			prefetched = client.takePrefetch(key)
		}
	}
	return &sdkPager{
		pager:           pager,
		client:          client,
		containerClient: containerClient,
		container:       container,
		query:           query,
		parameters:      parameters,
		azParameters:    azParameters,
		options:         options,
		prefetched:      prefetched,
	}, nil
}

// sdkPager adapts *runtime.Pager[azcosmos.QueryItemsResponse] to Pager.
type sdkPager struct {
	pager           *runtime.Pager[azcosmos.QueryItemsResponse]
	client          *SDKQueryClient
	containerClient *azcosmos.ContainerClient
	container       string
	query           string
	parameters      []Parameter
	azParameters    []azcosmos.QueryParameter
	options         QueryOptions
	prefetched      chan sdkPrefetchResult
}

func (p *sdkPager) More() bool {
	return p.pager.More()
}

func (p *sdkPager) NextPage(ctx context.Context) (Page, error) {
	if p.prefetched != nil {
		ch := p.prefetched
		p.prefetched = nil
		select {
		case res := <-ch:
			if res.err == nil {
				if p.client != nil && res.page.HasContinuation {
					p.client.startPrefetch(ctx, p.containerClient, p.container, p.query, p.parameters, p.azParameters, p.options, res.page.ContinuationToken)
				}
				return res.page, nil
			}
		case <-ctx.Done():
			return Page{}, ctx.Err()
		}
	}
	response, err := p.pager.NextPage(ctx)
	if err != nil {
		return Page{}, err
	}
	page := Page{
		Items:              response.Items,
		RequestCharge:      float64(response.RequestCharge),
		FailedRequestCount: response.Diagnostics.FailedRequestCount(),
	}
	if response.ContinuationToken != nil {
		page.ContinuationToken = *response.ContinuationToken
		page.HasContinuation = true
		if p.client != nil {
			p.client.startPrefetch(ctx, p.containerClient, p.container, p.query, p.parameters, p.azParameters, p.options, page.ContinuationToken)
		}
	}
	return page, nil
}

// throttlePolicy is an azcore per-retry policy that counts HTTP 429
// (throttling) responses. It never records or logs request/response
// headers or bodies.
type throttlePolicy struct {
	counter *int64
}

func (observer *throttlePolicy) Do(req *policy.Request) (*http.Response, error) {
	response, err := req.Next()
	if response != nil && response.StatusCode == http.StatusTooManyRequests {
		atomic.AddInt64(observer.counter, 1)
	}
	return response, err
}
