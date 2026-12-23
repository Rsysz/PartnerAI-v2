import type {WebContents} from 'electron';

export function permissions(page: WebContents, looking: () => boolean, microphone: () => boolean): void {
  const {session} = page;
  session.setPermissionCheckHandler((contents, permission, _origin, details) => {
    if (contents !== page) return false;
    if (permission === 'display-capture') return looking();
    return permission === 'media' && details.isMainFrame && details.mediaType === 'audio' && microphone();
  });
  session.setPermissionRequestHandler((contents, permission, respond, details) => {
    if (contents !== page) return respond(false);
    if (permission === 'display-capture') return respond(looking());
    const types = 'mediaTypes' in details ? details.mediaTypes : undefined;
    respond(permission === 'media' && details.isMainFrame &&
      types?.length === 1 && types[0] === 'audio' && microphone());
  });
}
