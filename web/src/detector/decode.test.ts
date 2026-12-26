import { describe, expect, it } from 'vitest';
import { decode, letterbox, SIZE } from './decode';
import fixture from './parity.fixture.json';

// parity.fixture.json holds raw detector output and Python's decoded answer for four belt frames.
describe('matches edge/pipeline/decode.py', () => {
  it.each(Object.entries(fixture))('%s', (_, { raw, geometry, expected }) => {
    const found = decode(Float32Array.from(raw.flat()), geometry);
    expect(found.length).toBe(expected.length);
    found.forEach((f, i) => {
      f.box.forEach((v, k) => expect(v).toBeCloseTo(expected[i].box[k], 1));
      expect(f.score).toBeCloseTo(expected[i].score, 4);
      expect(f.sure).toBeCloseTo(expected[i].sure, 4);
      expect(f.material).toBe(expected[i].material);
    });
  });
});

it('letterboxes a portrait image with grey sides', () => {
  const { tensor, geometry } = letterbox(new Uint8ClampedArray(72 * 128 * 4).fill(255), 72, 128);
  expect(geometry).toMatchObject({ scale: 5, left: 140, top: 0 });
  expect(tensor[0]).toBeCloseTo(114 / 255);
  expect(tensor[SIZE / 2]).toBe(1);
});
