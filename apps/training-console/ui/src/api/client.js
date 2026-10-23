import {sha256Fallback} from './sha256.js';
export async function request(path, {method='GET', body, etag, signal, idempotencyKey} = {}) {
  const headers = {};
  if(idempotencyKey)headers['Idempotency-Key']=idempotencyKey;
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (etag) headers['If-None-Match'] = etag;
  const response = await fetch(path, {method, headers, body: body === undefined ? undefined : typeof body === 'string' ? body : JSON.stringify(body), signal, cache:'no-cache'});
  if (response.status === 304) return {notModified: true, etag};
  const text = await response.text();
  let data;
  try {data = JSON.parse(text);} catch {throw new Error(`HTTP ${response.status} 返回了无效 JSON`);}
  if (!response.ok) {
    const error = new Error(`HTTP ${response.status} · ${data.error?.code || 'ERROR'} · ${data.error?.message || text}`);
    error.status = response.status; error.data = data; throw error;
  }
  return {data, status:response.status, etag:response.headers.get('ETag')};
}

export async function sha256(buffer) {
  if(!globalThis.crypto?.subtle)return sha256Fallback(buffer);
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, '0')).join('');
}
