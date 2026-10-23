import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {sha256Fallback} from '../src/api/sha256.js';
test('HTTP intranet SHA256 matches standard vectors and multi-block payloads',()=>{
  for(const text of ['', 'abc', '中文接口动画', 'a'.repeat(64), 'x'.repeat(100000)]){
    const bytes=new TextEncoder().encode(text);
    assert.equal(sha256Fallback(bytes.buffer),createHash('sha256').update(bytes).digest('hex'));
  }
});
