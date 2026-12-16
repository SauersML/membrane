/**
 * An ordinary restart: stop() on one framework, then a new one on the same store, started as a host starts it.
 * A direct message is stored, and its turn is under way or waiting. After the restart it should still get its turn.
 */
import { it } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MembraneError } from '@animalabs/membrane';
import type { NormalizedRequest, StreamEvent, YieldingStream } from '@animalabs/membrane';
import type { ProcessEvent } from '../src/index.js';
import { AgentFramework } from '../src/index.js';
import { MockMembrane, MockYieldingStream, createMockResponse } from './helpers/mock-membrane.js';

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

const dm = (messageId: string, text: string) => ({
  type: 'mcpl:channel-incoming',
  serverId: 'chat',
  channelId: 'chat:dm:u-1',
  messageId,
  author: { id: 'u-1', name: 'someone' },
  content: [{ type: 'text', text }],
  timestamp: new Date().toISOString(),
  tags: ['chat:addressed'],
  triggerInference: true,
}) as unknown as ProcessEvent;

/** One scripted stream, for a turn's first call. */
class ScriptedStream implements YieldingStream {
  isWaitingForTools = false;
  pendingToolCallIds: string[] = [];
  toolDepth = 0;
  private end!: () => void;
  private readonly ended = new Promise<void>((resolve) => { this.end = resolve; });
  constructor(private readonly first: StreamEvent, private readonly goesOn: boolean) {}
  provideToolResults(): void { throw new Error('not waiting'); }
  cancel(): void { this.end(); }
  async *[Symbol.asyncIterator](): AsyncIterator<StreamEvent> {
    yield this.first;
    if (!this.goesOn) return;
    await this.ended;
    yield { type: 'aborted', reason: 'user' } as StreamEvent;
  }
}

/** The first call gets `first`, if given; every other call is answered. */
class Provider extends MockMembrane {
  constructor(private first?: () => YieldingStream) { super(); }
  override streamYielding(request: NormalizedRequest): YieldingStream {
    this.calls.push(request);
    const first = this.first;
    this.first = undefined;
    return first ? first() : new MockYieldingStream([createMockResponse([{ type: 'text', text: 'yes, here' }])]);
  }
}

const answering = () => new ScriptedStream(
  { type: 'tokens', content: 'yes, h', meta: { type: 'text', visible: true, blockIndex: 0 } } as StreamEvent, true);

const WAIT_MS = 1_500;
const limited = () => new ScriptedStream({
  type: 'error',
  error: new MembraneError({
    type: 'rate_limit', retryable: true, httpStatus: 429, retryAfterMs: WAIT_MS,
    message: 'usage limit reached', rawError: { status: 429 },
  }),
} as StreamEvent, false);

async function open(storePath: string, provider: Provider) {
  const fw = await AgentFramework.create({
    storePath,
    membrane: provider.asMembrane(),
    agents: [{ name: 'assistant', model: 'test-model', systemPrompt: 'You are a test agent.', proseRouting: 'disabled' }],
    modules: [],
    syncIntervalMs: 0,
    maintenanceIntervalMs: 0,
  });
  fw.start();
  return fw;
}

const until = async (what: string, test: () => boolean) => {
  for (let i = 0; i < 500 && !test(); i++) await sleep(10);
  assert.ok(test(), `never happened: ${what}`);
};

const said = (request: NormalizedRequest) => request.messages
  .flatMap((m) => m.content).map((b) => (b as { text?: string }).text ?? '').filter(Boolean);

const stored = (fw: AgentFramework) => fw.getAgent('assistant')!.getContextManager().queryMessages({}).messages
  .map((m) => `${m.participant}: ${m.content.map((b) => (b as { text?: string }).text ?? b.type).join(' ')}`);

const withStore = async (run: (path: string) => Promise<void>) => {
  const dir = mkdtempSync(join(tmpdir(), 'restart-unanswered-'));
  try { await run(join(dir, 'store.chronicle')); } finally { rmSync(dir, { recursive: true, force: true }); }
};

for (const [what, first, held] of [
  ['the agent is answering', answering, false],
  ['a provider limit holds the turn', limited, true],
] as const) {
  it(`a direct message gets its turn after a restart while ${what}`, () => withStore(async (path) => {
    const before = new Provider(first);
    const one = await open(path, before);
    one.pushEvent(dm('dm-1', 'are you there?'));
    await until('the first call', () => before.calls.length === 1);
    if (held) await until('the hold', () => one.providerWaitSnapshot('assistant').length === 1);
    await sleep(100);
    await one.stop();
    assert.equal(before.calls.length, 1);

    const after = new Provider();
    const two = await open(path, after);
    try {
      console.log(`[${what}] stored after the restart: ${JSON.stringify(stored(two))}`);
      if (held) console.log(`[${what}] waits after the restart: ${two.providerWaitSnapshot('assistant').length}`);
      await sleep(WAIT_MS + 2_000);
      const calls = after.calls.length;
      console.log(`[${what}] calls within ${WAIT_MS + 2_000} ms of the restart: ${calls}`);
      // What brings the agent back today: somebody writing again.
      two.pushEvent(dm('dm-2', 'hello??'));
      await until('a call for the second message', () => after.calls.length > calls);
      console.log(`[${what}] the request the second message made: ${JSON.stringify(said(after.calls[calls]!))}`);
      assert.equal(calls, 1, 'the message that was waiting got its turn');
    } finally { await two.stop(); }
  }));
}

it('control: without a restart, the turn a provider limit holds runs once the limit has passed', () => withStore(async (path) => {
  const provider = new Provider(limited);
  const fw = await open(path, provider);
  try {
    fw.pushEvent(dm('dm-1', 'are you there?'));
    await until('the first call', () => provider.calls.length === 1);
    await sleep(WAIT_MS + 2_000);
    assert.equal(provider.calls.length, 2);
  } finally { await fw.stop(); }
}));

it('control: a direct message to a framework started on a store that stopped idle gets its turn', () => withStore(async (path) => {
  const before = new Provider();
  const one = await open(path, before);
  one.pushEvent(dm('dm-1', 'are you there?'));
  await until('the first call', () => before.calls.length === 1);
  await sleep(300);
  await one.stop();
  const after = new Provider();
  const two = await open(path, after);
  try {
    await sleep(1_000);
    assert.equal(after.calls.length, 0, 'an answered message gets no second turn');
    two.pushEvent(dm('dm-2', 'and now?'));
    await until('the call for the new message', () => after.calls.length === 1);
  } finally { await two.stop(); }
}));
