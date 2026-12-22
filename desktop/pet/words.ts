/** Shared by both windows: *gestures* get a softer colour, and nothing is ever read as HTML. */
export function styled(text: string): (Node | string)[] {
  // The last gesture may still be growing, so its closing star is optional.
  return text.split(/(\*[^*\n]+(?:\*|$))/).filter(Boolean).map((part) => {
    if (!/^\*./.test(part)) return part;
    const gesture = document.createElement('i');
    gesture.textContent = part.replaceAll('*', '');
    return gesture;
  });
}
