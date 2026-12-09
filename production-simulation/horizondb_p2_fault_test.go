//go:build linux || darwin

package simulation_test

import (
	"context"
	"errors"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

const (
	p2CSVFaultExit       = 77
	p2TargetFaultName    = "lane-local target connectivity"
	p2TargetFaultFloor   = 60
	p2TargetFaultCeiling = 70
)

func requireP2TargetFaultRoute(t *testing.T, ctx context.Context, writer string) {
	t.Helper()
	dnsCtx, stop := context.WithTimeout(ctx, 10*time.Second)
	defer stop()
	addresses, err := (&net.Resolver{PreferGo: true}).LookupIPAddr(dnsCtx, writer)
	if err != nil || len(addresses) != 1 || !addresses[0].IP.Equal(net.IPv4(127, 0, 0, 1)) {
		t.Fatal("target fault worker lacks its isolated writer route")
	}
}

// Only the loader's private mount namespace resolves the writer via this
// relay. TLS remains end to end; the observer still connects to Azure directly.
type p2CSVProxy struct {
	listener net.Listener
	hosts    string
	mu       sync.Mutex
	blocked  bool
	denied   int
	sockets  map[net.Conn]net.Conn
}

func newP2CSVProxy(t *testing.T, ctx context.Context, writer, dir string) *p2CSVProxy {
	t.Helper()
	hosts := filepath.Join(dir, "loader.hosts")
	if err := os.WriteFile(hosts, []byte("127.0.0.1 localhost "+writer+"\n::1 localhost\n"), 0600); err != nil {
		t.Fatal(err)
	}
	proxy, err := listenP2CSVProxy(ctx, "127.0.0.1:5432", writer+":5432")
	if err != nil {
		t.Fatal(err)
	}
	proxy.hosts = hosts
	t.Cleanup(proxy.close)
	return proxy
}

func (p *p2CSVProxy) command(ctx context.Context, args []string) *exec.Cmd {
	prefix := []string{"--mount", "--propagation", "private", "--", "/bin/sh", "-ec",
		`mount --bind "$1" /etc/hosts; shift; exec "$@"`, "agefreighter-loader", p.hosts}
	return exec.CommandContext(ctx, "/usr/bin/unshare", append(prefix, args...)...)
}

func listenP2CSVProxy(ctx context.Context, address, writer string) (*p2CSVProxy, error) {
	listener, err := net.Listen("tcp4", address)
	if err != nil {
		return nil, err
	}
	proxy := &p2CSVProxy{listener: listener, sockets: make(map[net.Conn]net.Conn)}
	go func() {
		for {
			in, err := listener.Accept()
			if err != nil {
				return
			}
			proxy.mu.Lock()
			if proxy.blocked {
				proxy.denied++
				proxy.mu.Unlock()
				in.Close()
				continue
			}
			proxy.sockets[in] = nil
			proxy.mu.Unlock()
			go proxy.forward(ctx, in, writer)
		}
	}()
	return proxy, nil
}

func (p *p2CSVProxy) forward(ctx context.Context, in net.Conn, writer string) {
	defer in.Close()
	defer func() {
		p.mu.Lock()
		delete(p.sockets, in)
		p.mu.Unlock()
	}()
	out, err := (&net.Dialer{Timeout: 10 * time.Second}).DialContext(ctx, "tcp", writer)
	if err != nil {
		return
	}
	defer out.Close()
	p.mu.Lock()
	_, tracked := p.sockets[in]
	if tracked {
		p.sockets[in] = out
	}
	p.mu.Unlock()
	if !tracked {
		return
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = io.Copy(out, in)
		out.Close()
	}()
	_, _ = io.Copy(in, out)
	in.Close()
	<-done
}

func (p *p2CSVProxy) interrupt() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.blocked, p.denied = true, 0
	var closed int
	for in, out := range p.sockets {
		in.Close()
		if out != nil {
			out.Close()
			closed++
		}
		delete(p.sockets, in)
	}
	return closed
}

func (p *p2CSVProxy) restore() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.blocked = false
	return p.denied
}

func (p *p2CSVProxy) close() {
	p.interrupt()
	p.listener.Close()
}

func TestHorizonDBP2TargetFaultIsolation(t *testing.T) {
	backend, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer backend.Close()
	go func() {
		for {
			conn, err := backend.Accept()
			if err != nil {
				return
			}
			go func() {
				defer conn.Close()
				_, _ = io.Copy(conn, conn)
			}()
		}
	}()
	proxy, err := listenP2CSVProxy(t.Context(), "127.0.0.1:0", backend.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer proxy.close()
	dial := func(addr net.Addr) net.Conn {
		conn, err := net.DialTimeout("tcp", addr.String(), time.Second)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { conn.Close() })
		if err := conn.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
			t.Fatal(err)
		}
		return conn
	}
	probe := func(conn net.Conn) error {
		if _, err := conn.Write([]byte("X")); err != nil {
			return err
		}
		var reply [1]byte
		if _, err := io.ReadFull(conn, reply[:]); err != nil {
			return err
		}
		if reply[0] != 'X' {
			return errors.New("relay changed the data")
		}
		return nil
	}
	loader, observer := dial(proxy.listener.Addr()), dial(backend.Addr())
	if err := errors.Join(probe(loader), probe(observer)); err != nil {
		t.Fatal(err)
	}
	if proxy.interrupt() != 1 {
		t.Fatal("expected to close the loader's existing writer connection")
	}
	if probe(loader) == nil || probe(dial(proxy.listener.Addr())) == nil {
		t.Fatal("interruption did not close existing sockets and deny new ones")
	}
	if err := probe(observer); err != nil {
		t.Fatalf("the independent observer was interrupted: %v", err)
	}
	if denied := proxy.restore(); denied != 1 {
		t.Fatalf("saw %d denied reconnects, want 1", denied)
	}
	if err := probe(dial(proxy.listener.Addr())); err != nil {
		t.Fatalf("loader could not reconnect after restoration: %v", err)
	}
}
