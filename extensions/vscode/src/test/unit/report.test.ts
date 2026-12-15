import assert from "node:assert/strict";
import test from "node:test";
import { escapeHTML, reportHTML } from "../../core/report";

test("escapes every HTML-significant character", () => {
  assert.equal(
    escapeHTML(`<script data-x="'">&</script>`),
    "&lt;script data-x=&quot;&#39;&quot;&gt;&amp;&lt;/script&gt;"
  );
});

test("report webview disables scripts and escapes evidence", () => {
  const html = reportHTML("unsafe <title>", {
    value: "</pre><script>alert(1)</script><SCRIPT>alert(2)</SCRIPT>"
  });
  assert.match(html, /default-src 'none'/);
  const cspMatch = html.match(/style-src 'nonce-([A-Za-z0-9+/=]{24})'/);
  assert.ok(cspMatch, "expected base64 CSP nonce");
  assert.equal(html.includes(`<style nonce="${cspMatch[1]}">`), true);
  assert.equal(html.toLowerCase().includes("<script"), false);
  assert.match(
    html,
    /&lt;script&gt;alert\(1\)&lt;\/script&gt;&lt;SCRIPT&gt;alert\(2\)&lt;\/SCRIPT&gt;/
  );
  assert.match(html, /unsafe &lt;title&gt;/);
});
