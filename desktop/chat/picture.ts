/** Only the finished JPEG leaves the chat window. */

const LONGEST = 1600;
export const JPEG = 'data:image/jpeg;base64,';

async function jpeg(file: File): Promise<string | null> {
  let bitmap: ImageBitmap | undefined;
  try {
    bitmap = await createImageBitmap(file, {imageOrientation: 'from-image'});
    const scale = Math.min(1, LONGEST / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const pen = canvas.getContext('2d')!;
    pen.fillStyle = 'white';
    pen.fillRect(0, 0, canvas.width, canvas.height);
    pen.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const url = canvas.toDataURL('image/jpeg', 0.9);
    return url.startsWith(JPEG) ? url.slice(JPEG.length) : null;
  } catch {
    return null;
  } finally {
    bitmap?.close();
  }
}

export function pictures(button: HTMLElement, take: (reading: Promise<string | null>) => void): void {
  function pick(files?: FileList): boolean {
    const file = files && [...files].find((file) => file.type.startsWith('image/'));
    if (!file) return false;
    take(jpeg(file));
    return true;
  }

  const chooser = document.createElement('input');
  chooser.type = 'file';
  chooser.accept = 'image/*';
  chooser.addEventListener('change', () => {
    const file = chooser.files?.[0];
    if (file) take(jpeg(file));
    chooser.value = ''; // He can pick the same file again.
  });
  button.addEventListener('click', () => chooser.click());
  addEventListener('paste', (event) => {
    if (pick(event.clipboardData?.files)) event.preventDefault();
  });
  addEventListener('dragover', (event) => event.preventDefault());
  addEventListener('drop', (event) => {
    event.preventDefault();
    pick(event.dataTransfer?.files);
  });
}
