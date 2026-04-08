import { bootstrapApplication } from '@angular/platform-browser';
import { AppComponent } from './app/app.component';
import { appConfig } from './app/app.config';

const RESIZE_OBSERVER_MESSAGES = [
  'ResizeObserver loop completed with undelivered notifications.',
  'ResizeObserver loop limit exceeded',
];

function isResizeObserverLoopMessage(message: string | undefined): boolean {
  return typeof message === 'string' &&
    RESIZE_OBSERVER_MESSAGES.some((knownMessage) => message.includes(knownMessage));
}

if (typeof window !== 'undefined') {
  window.addEventListener('error', (event) => {
    if (isResizeObserverLoopMessage(event.message)) {
      event.preventDefault();
    }
  });
}

bootstrapApplication(AppComponent, appConfig).catch((err) =>
  console.error(err)
);
