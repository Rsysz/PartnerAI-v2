export function styled(text: string): (Node | string)[] {
  return text.split(/(\*[^*\n]+(?:\*|$))/).filter(Boolean).map((part) => {
    if (!/^\*./.test(part)) return part;
    const gesture = document.createElement('i');
    gesture.textContent = part.replaceAll('*', '');
    return gesture;
  });
}
