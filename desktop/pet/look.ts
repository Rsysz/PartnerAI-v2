const LONGEST_SIDE = 1600;
const JPEG_QUALITY = 0.85;

export async function look(media: string): Promise<string | null> {
  const only = {
    chromeMediaSource: 'desktop',
    chromeMediaSourceId: media,
    maxWidth: LONGEST_SIDE,
    maxHeight: LONGEST_SIDE,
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
    return canvas.toDataURL('image/jpeg', JPEG_QUALITY).split(',')[1]!;
  } finally {
    for (const track of stream.getTracks()) track.stop();
  }
}
