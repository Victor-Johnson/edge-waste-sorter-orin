import * as ort from 'onnxruntime-web/webgpu';
import selfcheck from '../data/selfcheck.json';
import { decode, letterbox, SIZE, type Found } from './decode';

const MODEL = '/model/detector-fp16.onnx';
let session: ort.InferenceSession | null = null;
let backend = '';

async function download(): Promise<Uint8Array> {
  const response = await fetch(MODEL);
  const type = response.headers.get('Content-Type') ?? '';
  if (!response.ok || type.includes('html')) throw new Error('The model file could not be downloaded.');
  const total = Number(response.headers.get('Content-Length')) || 0;
  const reader = response.body!.getReader();
  const parts: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    postMessage({ type: 'progress', received, total });
  }
  const bytes = new Uint8Array(received);
  let at = 0;
  for (const part of parts) { bytes.set(part, at); at += part.length; }
  return bytes;
}

async function canUseGpu() {
  try {
    const adapter = await (navigator as any).gpu?.requestAdapter();
    return Boolean(adapter?.features.has('shader-f16'));
  } catch { return false; }
}

async function detect(model: ort.InferenceSession, pixels: Uint8ClampedArray, width: number, height: number): Promise<Found[]> {
  const { tensor, geometry } = letterbox(pixels, width, height);
  const input = new ort.Tensor('float32', tensor, [1, 3, SIZE, SIZE]);
  const result = await model.run({ [model.inputNames[0]]: input });
  return decode(await result[model.outputNames[0]].getData() as Float32Array, geometry);
}

/** Graphics drivers vary, so compare one known picture with its saved answer before trusting them. */
async function givesKnownAnswer(model: ort.InferenceSession) {
  const image = await createImageBitmap(await (await fetch(selfcheck.image)).blob());
  const context = new OffscreenCanvas(image.width, image.height).getContext('2d')!;
  context.drawImage(image, 0, 0);
  const { data } = context.getImageData(0, 0, image.width, image.height);
  const found = await detect(model, data, image.width, image.height);
  return selfcheck.expected.every((want) => found.some((f) => Math.abs(f.sure - want.sure) < 0.05
    && f.box.every((v, i) => Math.abs(v - want.box[i]) < 12)));
}

async function load() {
  if (session) return session;
  const bytes = await download();
  postMessage({ type: 'preparing' });
  if (await canUseGpu()) {
    try {
      const candidate = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
      if (await givesKnownAnswer(candidate)) {
        session = candidate;
        backend = 'graphics card';
        return session;
      }
      await candidate.release();
      console.warn('WebGPU gave a wrong answer on the check picture, using the processor instead');
    } catch (error) { console.warn('WebGPU failed, using the processor instead', error); }
  }
  session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  backend = 'processor';
  return session;
}

// The runtime starts its helper threads from this same bundled file; leave their messages alone.
const isHelperThread = self.name.startsWith('em-pthread');

if (!isHelperThread) self.onmessage = async (event: MessageEvent<{ pixels: Uint8ClampedArray; width: number; height: number }>) => {
  try {
    const model = await load();
    postMessage({ type: 'looking' });
    const { pixels, width, height } = event.data;
    const started = performance.now();
    const found = await detect(model, pixels, width, height);
    postMessage({ type: 'done', found, ms: performance.now() - started, backend });
  } catch (error) {
    postMessage({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
};
