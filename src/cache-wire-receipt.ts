import { createHash } from 'node:crypto';
import { isLongPlainText } from './utils/json-size.js';

export interface CacheWireMarkerReceipt {
  ordinal: number;
  prefixHash: string;
  estimatedOffset: number;
}

export interface CacheWireReceipt {
  requestHash: string;
  markers: CacheWireMarkerReceipt[];
}

/** Hash a request and every marked prefix in it. Token offsets are estimates. */
export function computeCacheWireReceipt(rawRequest: unknown): CacheWireReceipt {
  const whole = pieceHash();
  writeStable(rawRequest, whole.write);
  const prefix = pieceHash();
  const markers: CacheWireMarkerReceipt[] = [];
  let chars = 0;
  flattenWireBlocks(rawRequest).forEach((unit, index) => {
    prefix.write(index === 0 ? '[' : ',');
    writeStable(unit.identity, prefix.write);
    chars += unit.estimatedChars;
    if (unit.marked) {
      markers.push({
        ordinal: markers.length,
        prefixHash: prefix.digest(']'),
        estimatedOffset: Math.ceil(chars / 4),
      });
    }
  });
  return { requestHash: whole.digest(), markers };
}

interface ReceiptUnit {
  identity: unknown;
  marked: boolean;
  estimatedChars: number;
}

function flattenWireBlocks(rawRequest: unknown): ReceiptUnit[] {
  if (!rawRequest || typeof rawRequest !== 'object') {
    return [{ identity: rawRequest, marked: false, estimatedChars: stableLength(rawRequest) }];
  }
  const request = rawRequest as Record<string, unknown>;
  const out: ReceiptUnit[] = [];
  if (Array.isArray(request.tools)) {
    request.tools.forEach((tool, index) => out.push({
      identity: { surface: 'tool', index, tool },
      marked: hasCacheControl(tool),
      estimatedChars: stableLength(tool),
    }));
  } else if (request.tools !== undefined) {
    out.push({
      identity: { surface: 'tools', value: request.tools },
      marked: hasCacheControl(request.tools),
      estimatedChars: stableLength(request.tools),
    });
  }
  if (request.system !== undefined) {
    const system = request.system;
    if (Array.isArray(system)) {
      system.forEach((block, index) => out.push({
        identity: { surface: 'system', index, block },
        marked: hasCacheControl(block),
        estimatedChars: stableLength(block),
      }));
    } else {
      out.push({
        identity: { surface: 'system', value: system },
        marked: hasCacheControl(system),
        estimatedChars: stableLength(system),
      });
    }
  }
  if (Array.isArray(request.messages)) {
    request.messages.forEach((message, messageIndex) => {
      if (!message || typeof message !== 'object') {
        out.push({
          identity: { surface: 'message', messageIndex, value: message },
          marked: false,
          estimatedChars: stableLength(message),
        });
        return;
      }
      const record = message as Record<string, unknown>;
      const content = (message as Record<string, unknown>).content;
      if (Array.isArray(content) && content.length === 0 && record.output_config != null) {
        out.push({
          identity: { surface: 'message', messageIndex, role: record.role, output_config: record.output_config },
          marked: false,
          estimatedChars: stableLength(message),
        });
      } else if (Array.isArray(content)) {
        content.forEach((block, blockIndex) => out.push({
          identity: {
            surface: 'message-block', messageIndex, blockIndex,
            role: record.role, block,
            ...(record.output_config != null ? { output_config: record.output_config } : {}),
          },
          marked: hasCacheControl(block),
          estimatedChars: stableLength({ role: record.role, content: [block] }),
        }));
      } else {
        out.push({
          identity: {
            surface: 'message', messageIndex, role: record.role, content,
            ...(record.output_config != null ? { output_config: record.output_config } : {}),
          },
          marked: hasCacheControl(message),
          estimatedChars: stableLength(message),
        });
      }
    });
  }
  return out;
}

function hasCacheControl(value: unknown): boolean {
  return Boolean(value && typeof value === 'object' && (value as Record<string, unknown>).cache_control);
}

/** Writes `value` as JSON with sorted keys, in pieces: a request can hold many MB of images, and one string of it all is a copy. */
function writeStable(value: unknown, write: (piece: string) => void): void {
  if (Array.isArray(value)) {
    write('[');
    value.forEach((item, index) => {
      if (index > 0) write(',');
      writeStable(item, write);
    });
    write(']');
  } else if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    write('{');
    Object.keys(record).sort().forEach((key, index) => {
      write(`${index > 0 ? ',' : ''}${JSON.stringify(key)}:`);
      writeStable(record[key], write);
    });
    write('}');
  } else if (isLongPlainText(value)) {
    write('"');
    write(value);
    write('"');
  } else {
    write(JSON.stringify(value) ?? 'null');
  }
}

function stableLength(value: unknown): number {
  let length = 0;
  writeStable(value, (piece) => { length += piece.length; });
  return length;
}

/** A sha256 of text given in pieces, readable at any point. Short pieces are joined first, since each update has a fixed cost. */
function pieceHash() {
  const hash = createHash('sha256');
  let held = '';
  return {
    write(piece: string): void {
      if (held.length + piece.length > 65_536) {
        hash.update(held);
        held = '';
      }
      if (piece.length > 65_536) hash.update(piece);
      else held += piece;
    },
    digest: (end = ''): string => hash.copy().update(held + end).digest('hex'),
  };
}
