// Shared by the demo and the dashboard.
export const NAMES = { WALKING: 'Walking', WALKING_UPSTAIRS: 'Walking upstairs', WALKING_DOWNSTAIRS: 'Walking downstairs',
  SITTING: 'Sitting', STANDING: 'Standing', LAYING: 'Laying' };
export const N = 561;
export const $ = (s) => document.querySelector(s);

export async function getJSON(name) {
  const r = await fetch(`/static/data/${name}`);
  if (!r.ok) throw new Error(`Could not load ${name}.`);
  return r.json();
}
export async function getArray(name, Type) {
  const r = await fetch(`/static/data/${name}`);
  if (!r.ok) throw new Error(`Could not load ${name}.`);
  return new Type(await r.arrayBuffer());
}

// The phone's half of the model: subtract the mean, project onto d components.
export class Encoder {
  static async load() {
    const e = new Encoder(); e.weights = await getArray('encoder.bin', Float32Array);
    e.d = e.weights.length / N - 1; return e;
  }
  encode(x) {
    const w = this.weights, out = new Array(this.d);
    for (let k = 0; k < this.d; k++) {
      let s = 0; const row = (k + 1) * N;
      for (let j = 0; j < N; j++) s += (x[j] - w[j]) * w[row + j];
      out[k] = Math.fround(s);          // each value travels as 4 bytes in the product
    }
    return out;
  }
}

export async function post(path, body) {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const answer = await r.json().catch(() => ({ error: `The server answered with status ${r.status}.` }));
  if (!r.ok) throw new Error(answer.error || 'The request failed.');
  return answer;
}
export function bytes(n) {
  const f = (v) => v.toFixed(v < 100 ? 1 : 0);
  return n < 1e3 ? `${n} B` : n < 1e6 ? `${f(n / 1e3)} kB` : n < 1e9 ? `${f(n / 1e6)} MB` : `${(n / 1e9).toFixed(2)} GB`;
}
