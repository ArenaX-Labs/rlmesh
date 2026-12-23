import assert from "node:assert/strict";
import { mock, test } from "node:test";
import { protocols, ReconnectingSocket } from "../src/socket.js";

class FakeSocket {
  static all: FakeSocket[] = [];
  static readonly OPEN = 1;
  readyState = 0;
  onopen?: () => void;
  onclose?: (e: { code: number; reason: string }) => void;
  constructor(readonly url: string) {
    FakeSocket.all.push(this);
  }
  open = () => ((this.readyState = 1), this.onopen?.());
  drop = (code: number) => ((this.readyState = 3), this.onclose?.({ code, reason: "" }));
  close = () => (this.readyState = 3);
  send() {}
}

test("a socket reconnects with a growing delay, and never after a final close", (t) => {
  mock.timers.enable({ apis: ["setTimeout"] });
  mock.method(Math, "random", () => 1);
  t.after(() => (mock.timers.reset(), mock.restoreAll()));
  (globalThis as any).WebSocket = FakeSocket;
  const closes: [number, boolean][] = [];
  const socket = new ReconnectingSocket("ws://gw/state", protocols("t"), {
    open: () => {},
    message: () => {},
    close: (code, _, final) => closes.push([code, final]),
  });
  for (const [failure, delay] of [100, 200, 400].entries()) {
    FakeSocket.all.at(-1)!.drop(1006);
    assert.equal(socket.isOpen, false);
    mock.timers.tick(delay - 1);
    assert.equal(FakeSocket.all.length, failure + 1);
    mock.timers.tick(1);
    assert.equal(FakeSocket.all.length, failure + 2);
  }
  FakeSocket.all.at(-1)!.open();
  assert.ok(socket.isOpen);
  FakeSocket.all.at(-1)!.drop(4410);
  mock.timers.tick(60_000);
  assert.equal(FakeSocket.all.length, 4);
  assert.deepEqual(closes, [
    [1006, false],
    [1006, false],
    [1006, false],
    [4410, true],
  ]);
});

test("the token travels as a subprotocol", () => {
  assert.deepEqual(
    [protocols(), protocols("abc")],
    [["rlmesh.v2"], ["rlmesh.v2", "rlmesh.token.abc"]],
  );
});
