/** Characters JSON writes escaped. Any surrogate counts here, though JSON escapes only a lone one. */
const ESCAPED = /["\\\u0000-\u001f\ud800-\udfff]/;

/** Whether `value` is long text that JSON writes unchanged between its quotes, as an image's base64 is. */
export function isLongPlainText(value: unknown): value is string {
  return typeof value === 'string' && value.length > 1024 && !ESCAPED.test(value);
}

/** `JSON.stringify(value).length`, without making a copy of the images in `value` to count them. */
export function jsonLength(value: unknown): number {
  let plain = 0;
  const rest = JSON.stringify(value, (_key, item: unknown) => {
    if (!isLongPlainText(item)) return item;
    plain += item.length;
    return '';
  });
  return rest.length + plain;
}
