import { describe, expect, it } from 'vitest';
import { computeCacheWireReceipt } from '../../src/cache-wire-receipt.js';

describe('cache wire receipt', () => {
  it('hashes the exact request and marked prefixes deterministically', () => {
    const raw = {
      tools: [{ name: 'x' }],
      system: [{ type: 'text', text: 's' }],
      messages: [{
        role: 'user',
        content: [
          { type: 'text', text: 'a', cache_control: { type: 'ephemeral' } },
          { type: 'text', text: 'b', cache_control: { type: 'ephemeral' } },
        ],
      }],
    };
    const first = computeCacheWireReceipt(raw);
    const second = computeCacheWireReceipt(raw);
    expect(first).toEqual(second);
    expect(first.markers).toHaveLength(2);
    expect(first.markers[0]!.prefixHash).not.toBe(first.markers[1]!.prefixHash);
    expect(first.markers[1]!.estimatedOffset).toBeGreaterThan(first.markers[0]!.estimatedOffset);
  });

  it('changes request identity when immutable wire content changes', () => {
    const a = computeCacheWireReceipt({ system: 'a', messages: [] });
    const b = computeCacheWireReceipt({ system: 'b', messages: [] });
    expect(a.requestHash).not.toBe(b.requestHash);
  });

  it('receipts tool breakpoints instead of hiding them inside the tools array', () => {
    const receipt = computeCacheWireReceipt({
      tools: [
        { name: 'a', input_schema: { type: 'object' } },
        { name: 'b', input_schema: { type: 'object' }, cache_control: { type: 'ephemeral' } },
      ],
      messages: [],
    });
    expect(receipt.markers).toHaveLength(1);
  });

  it('includes message role and envelope identity in marked-prefix hashes', () => {
    const block = { type: 'text', text: 'same', cache_control: { type: 'ephemeral' } };
    const user = computeCacheWireReceipt({ messages: [{ role: 'user', content: [block] }] });
    const assistant = computeCacheWireReceipt({ messages: [{ role: 'assistant', content: [block] }] });
    expect(user.markers).toHaveLength(1);
    expect(assistant.markers).toHaveLength(1);
    expect(user.markers[0]!.prefixHash).not.toBe(assistant.markers[0]!.prefixHash);
  });

  it('keeps its hashes and offsets with four markers, which stored receipts are compared with', () => {
    const cache_control = { type: 'ephemeral' };
    const text = 'zz "quoted" \\ line\nbreak \u0001 caf\u00e9 \u6f22 \ud83d\ude00 lone \ud83d.';
    const data = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.alloc(300_000, 7)]).toString('base64');
    expect(computeCacheWireReceipt({
      model: 'zz', max_tokens: 1, stream: undefined,
      tools: [{ name: 'zz_a', input_schema: { type: 'object', properties: {} } }, { name: 'zz_b', cache_control }],
      system: [{ type: 'text', text: text.repeat(100), cache_control }],
      messages: [
        { role: 'user', content: 'zz' },
        { role: 'user', content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data } }, { type: 'text', text, cache_control }] },
        { role: 'system', content: [], output_config: { effort: 'low' } },
        { role: 'assistant', content: [{ type: 'text', text: 'zz'.repeat(70_000), cache_control }], output_config: { effort: 'high' } },
        null,
      ],
    })).toEqual({
      requestHash: 'f6286506a6b3da733e80933bb4190176197de8f31e464b89909247d698e6751d',
      markers: [
        { ordinal: 0, prefixHash: '8668792f934d16d0c000f0a8214d7d57e6b5213404050b39029390db68016593', estimatedOffset: 29 },
        { ordinal: 1, prefixHash: '4b3d6bae2255d009e6574811160d5a02374e3ec77ed1fb46c29eabd4a234eedb', estimatedOffset: 1495 },
        { ordinal: 2, prefixHash: 'd7038e20f2177933d8b71687be7e4f4b9b905845d3351270497c0af1397dff53', estimatedOffset: 101569 },
        { ordinal: 3, prefixHash: 'c7995899188dfc21d4c861596e78d503fe0624fc2c18d34ed95bb9c7ea1f154e', estimatedOffset: 136608 },
      ],
    });
  });
});
