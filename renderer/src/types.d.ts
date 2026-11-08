export {};

import type { OveBridge } from './browserBridge';

declare global {
  interface Window {
    ove: OveBridge;
  }
}
