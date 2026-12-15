import { createHash } from 'node:crypto';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { computeCacheWireReceipt, type CacheWireReceipt } from '../../src/cache-wire-receipt.js';
import { AnthropicXmlFormatter } from '../../src/formatters/anthropic-xml.js';
import { CompletionsFormatter } from '../../src/formatters/completions.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import type { PrefillFormatter } from '../../src/formatters/types.js';
import { Membrane } from '../../src/membrane.js';
import {
  AnthropicAdapter, BedrockAdapter, GeminiAdapter, OpenAIAdapter, OpenAICompatibleAdapter,
  OpenAICompletionsAdapter, OpenAIResponsesAPIAdapter, OpenAIResponsesAdapter, OpenRouterAdapter,
} from '../../src/providers/index.js';
import type { NormalizedRequest, ProviderAdapter } from '../../src/types/index.js';
import { jsonLength } from '../../src/utils/json-size.js';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const PNG = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.alloc(300_000, 7)]).toString('base64');
const AWKWARD = 'zz "quoted" \\ line\nbreak \u0001 café 漢 😀 lone \ud83d.';
const image = { type: 'image' as const, source: { type: 'base64' as const, data: PNG, mediaType: 'image/png' } };

const request = (model: string): NormalizedRequest => ({
  system: AWKWARD,
  messages: [
    { participant: 'User', content: [{ type: 'text', text: AWKWARD.repeat(100) }, image], cacheBreakpoint: true },
    { participant: 'Claude', content: [{ type: 'tool_use', id: 'toolu_zz', name: 'zz_shot', input: { b: AWKWARD, a: [1, null, true] } }] },
    { participant: 'User', content: [{ type: 'tool_result', toolUseId: 'toolu_zz', content: [{ type: 'text', text: AWKWARD }, image] }], cacheBreakpoint: true },
    { participant: 'User', content: [{ type: 'text', text: 'zz' }] },
  ],
  tools: [{ name: 'zz_shot', description: AWKWARD, inputSchema: { type: 'object', properties: { b: { type: 'string' } } } }],
  config: { model, maxTokens: 64 },
});

const quiet = { cacheKeepalive: { enabled: false } };
const adapters: Array<[name: string, create: () => ProviderAdapter, formatter: PrefillFormatter, model: string]> = [
  ['Anthropic', () => new AnthropicAdapter({ apiKey: 'zz', ...quiet }), new NativeFormatter(), 'claude-sonnet-4-5'],
  ['Anthropic, XML tools', () => new AnthropicAdapter({ apiKey: 'zz', ...quiet }), new AnthropicXmlFormatter({ toolMode: 'xml' }), 'claude-sonnet-4-5'],
  ['Bedrock', () => new BedrockAdapter({ accessKeyId: 'zz', secretAccessKey: 'zz' }), new NativeFormatter(), 'anthropic.claude-sonnet-4-5-20250929-v1:0'],
  ['OpenAI', () => new OpenAIAdapter({ apiKey: 'zz' }), new NativeFormatter(), 'gpt-4o'],
  ['OpenAI-compatible', () => new OpenAICompatibleAdapter({ baseURL: 'http://zz.invalid/v1' }), new NativeFormatter(), 'zz'],
  ['OpenAI completions', () => new OpenAICompletionsAdapter({ baseURL: 'http://zz.invalid/v1' }), new CompletionsFormatter(), 'zz'],
  ['OpenAI Responses', () => new OpenAIResponsesAPIAdapter({ apiKey: 'zz' }), new OpenAIResponsesFormatter(), 'gpt-5.4'],
  ['OpenAI images', () => new OpenAIResponsesAdapter({ apiKey: 'zz' }), new NativeFormatter(), 'gpt-image-1'],
  ['Gemini', () => new GeminiAdapter({ apiKey: 'zz' }), new NativeFormatter(), 'gemini-2.5-pro'],
  ['OpenRouter', () => new OpenRouterAdapter({ apiKey: 'zz' }), new NativeFormatter(), 'anthropic/claude-sonnet-4.5'],
];

/** Sends the request to a provider that refuses it, and returns the bodies it was sent. */
async function bodiesOf(create: () => ProviderAdapter, formatter: PrefillFormatter, asked: NormalizedRequest, call: 'complete' | 'stream'): Promise<string[]> {
  const bodies: string[] = [];
  vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init: RequestInit) => {
    bodies.push(init.body instanceof FormData
      ? (await Promise.all([...init.body].map(async ([key, value]) => `${key}=${typeof value === 'string' ? value : await value.text()}`))).join('&')
      : String(init.body));
    return new Response('{"error":{"message":"zz"}}', { status: 400, headers: { 'content-type': 'application/json' } });
  }));
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  await new Membrane(create(), { formatter })[call](asked).then(() => { throw new Error('the provider refused it'); }, () => {});
  return bodies;
}

const digest = (text: string) => createHash('sha256').update(text).digest('hex').slice(0, 16);

/**
 * A provider caches a prompt by its exact bytes. These are the hashes of the
 * bodies membrane 1c515ad sent; only a deliberate change to a request moves one.
 */
const SENT: Record<string, Record<'complete' | 'stream', string[]>> = GOLDEN_SENT;

describe('the bytes sent to a provider', () => {
  it.each(adapters)('%s: are the same as before', async (name, create, formatter, model) => {
    const sent = {
      complete: (await bodiesOf(create, formatter, request(model), 'complete')).map(digest),
      stream: (await bodiesOf(create, formatter, request(model), 'stream')).map(digest),
    };
    expect(sent).toEqual(SENT[name]);
  });
});

describe('one request is written out once', () => {
  it.each(['complete', 'stream'] as const)('Anthropic %s: the body is the only full-size text made of it', async (call) => {
    const receipts: CacheWireReceipt[] = [];
    const stringify = JSON.stringify;
    let fullSize = 0;
    vi.spyOn(JSON, 'stringify').mockImplementation(((...args: Parameters<typeof stringify>) => {
      const text = stringify(...args);
      if (text?.length >= PNG.length) fullSize++;
      return text;
    }) as typeof stringify);

    const [body] = await bodiesOf(adapters[0]![1], new NativeFormatter(), {
      ...request('claude-sonnet-4-5'), onCacheWireReceipt: (receipt) => { receipts.push(receipt); },
    }, call);

    expect(fullSize).toBe(1);
    expect(receipts).toHaveLength(1);
    expect(receipts[0]!.markers.length).toBeGreaterThan(1);
    expect(body).toContain(PNG);
  });
});

it('jsonLength is the length of the JSON', () => {
  for (const value of [
    request('zz'), [], null, 'zz', AWKWARD.repeat(100), PNG, [PNG, AWKWARD],
    { a: undefined, b: () => 1, c: new Date(0), d: [undefined, 1.5], [AWKWARD]: PNG },
    ...['"', '\\', '\n', '\u001f', '\u007f', '\ud83d', '\ude00', '😀', ' '].map((c) => 'z'.repeat(2_000) + c),
  ]) expect(jsonLength(value)).toBe(JSON.stringify(value).length);
});

it('a receipt\'s hashes and offsets are the same as before', () => {
  const cache_control = { type: 'ephemeral' };
  expect(computeCacheWireReceipt({
    model: 'zz', max_tokens: 1, stream: undefined,
    tools: [{ name: 'zz_a', input_schema: { type: 'object', properties: {} } }, { name: 'zz_b', cache_control }],
    system: [{ type: 'text', text: AWKWARD.repeat(100), cache_control }],
    messages: [
      { role: 'user', content: 'zz' },
      { role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: PNG } }, { type: 'text', text: AWKWARD, cache_control }] },
      { role: 'system', content: [], output_config: { effort: 'low' } },
      { role: 'assistant', content: [{ type: 'text', text: 'zz'.repeat(70_000), cache_control }], output_config: { effort: 'high' } },
      null,
    ],
  })).toEqual(GOLDEN_RECEIPT);
});
