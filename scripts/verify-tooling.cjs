const assert = require('node:assert/strict');
const http = require('node:http');
const Faye = require('../cancer-histology-frontend/node_modules/faye-websocket');
const version = require('../cancer-histology-frontend/node_modules/websocket-driver/package.json').version;
assert.equal(version, '0.8.3');
const server = http.createServer();
server.on('upgrade', (request, socket, head) => {
  const ws = new Faye(request, socket, head);
  ws.on('message', event => ws.send(event.data));
});
const timeout = setTimeout(() => { console.error('WebSocket smoke test timed out'); process.exit(1); }, 10000);
server.listen(0, '127.0.0.1', () => {
  const client = new Faye.Client(`ws://127.0.0.1:${server.address().port}/`);
  client.on('open', () => client.send('portfolio-tooling-smoke'));
  client.on('error', event => { throw new Error(event.message); });
  client.on('message', event => {
    assert.equal(event.data, 'portfolio-tooling-smoke');
    client.close();
  });
  client.on('close', () => {
    clearTimeout(timeout);
    server.close(() => console.log('PASS: patched websocket-driver 0.8.3 client/server echo via faye-websocket'));
  });
});
