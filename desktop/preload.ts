import {contextBridge, ipcRenderer} from 'electron';
import type {Partner} from './bridge';

const partner: Partner<unknown, unknown> = {
  send: (message) => ipcRenderer.send('window', message),
  listen: (take) => ipcRenderer.on('desk', (_event, message) => take(message)),
};
contextBridge.exposeInMainWorld('partner', partner);
