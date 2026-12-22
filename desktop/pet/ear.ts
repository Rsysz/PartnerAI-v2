/** One opening of the microphone. The returned function also cancels an opening in progress. */
import type {FromPet} from '../bridge';
import {RATE, Utterance} from '../input/utterance';

type Heard = Extract<FromPet, {type: 'heard'}>;
const LIMIT = 65_000; // a full minute of samples, with room for delivery

function stop(stream: MediaStream): void {
  for (const track of stream.getTracks()) {
    track.onended = null;
    track.stop();
  }
}

export function listen(show: (level: number | null) => void, heard: (message: Heard) => void): () => void {
  let closed = false;
  let stream: MediaStream | null = null;
  let context: AudioContext | null = null;
  let tap: AudioWorkletNode | null = null;
  // A stalled device may send neither samples nor an end event.
  let limit = setTimeout(fail, LIMIT);

  function close(): void {
    if (closed) return;
    closed = true;
    clearTimeout(limit);
    if (stream) stop(stream);
    if (tap) {
      tap.port.onmessage = tap.onprocessorerror = null;
      tap.port.close();
      tap.disconnect();
    }
    void context?.close();
    show(null);
  }

  function finish(message: Heard): void {
    if (closed) return;
    close();
    heard(message);
  }

  function fail(): void {
    finish({type: 'heard', audio: null, problem: 'failed'});
  }

  async function open(): Promise<void> {
    const options = {sampleRate: RATE, sinkId: {type: 'none'}};
    context = new AudioContext(options);
    await context.audioWorklet.addModule('tap.js');
    if (closed) return;
    const audio = {channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true};
    stream = await navigator.mediaDevices.getUserMedia({audio, video: false});
    if (closed) return stop(stream);
    clearTimeout(limit);
    limit = setTimeout(fail, LIMIT);
    const track = stream.getAudioTracks()[0]!;
    if (track.readyState === 'ended') return fail();
    track.onended = fail;
    show(0);

    const sentence = new Utterance();
    tap = new AudioWorkletNode(context, 'tap', {channelCount: 1, channelCountMode: 'explicit'});
    tap.onprocessorerror = fail;
    tap.port.onmessage = ({data}: MessageEvent<Float32Array>) => {
      const before = sentence.level;
      const result = sentence.take(data);
      if (result === 'silence') return finish({type: 'heard', audio: null, problem: result});
      if (result) return finish({type: 'heard', audio: result, problem: null});
      if (sentence.level !== before) show(sentence.level);
    };
    context.createMediaStreamSource(stream).connect(tap).connect(context.destination);
    await context.resume();
  }

  void open().catch((error: Error) => {
    const problem = error.name === 'NotAllowedError' ? 'denied'
      : error.name === 'NotFoundError' ? 'missing' : 'failed';
    finish({type: 'heard', audio: null, problem});
  });
  return close;
}
