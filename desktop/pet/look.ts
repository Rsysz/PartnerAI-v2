/** A1 · One frame of one source. Null when the source does not exist any more. */

const LONGEST = 1600;
const QUALITY = 0.85;

export async function look(media: string): Promise<string | null> {
  const only = {
    chromeMediaSource: 'desktop',
    chromeMediaSourceId: media,
    maxWidth: LONGEST,
    maxHeight: LONGEST,
    maxFrameRate: 5,
  };
  let stream: MediaStream;
  try {
    const video = {mandatory: only} as MediaTrackConstraints;
    stream = await navigator.mediaDevices.getUserMedia({audio: false, video});
  } catch (error) {
    if ((error as Error).name === 'NotReadableError') return null;
    throw error;
  }
  try {
    const video = document.createElement('video');
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d')!.drawImage(video, 0, 0);
    // The functions that return a Blob wait for an idle moment, which a hidden window may never have.
    return canvas.toDataURL('image/jpeg', QUALITY).split(',')[1]!;
  } finally {
    for (const track of stream.getTracks()) track.stop();
  }
}
