/// <reference types="vite/client" />
import { createRoot } from 'react-dom/client';

const rootElement = document.getElementById('root');
if (!rootElement) {
  throw new Error('#root not found in index.html');
}

if (new URLSearchParams(location.search).get('scene') === 'alpine-pass') {
  void import('./alpinePassPage.js').then(({ openAlpinePass }) => openAlpinePass(rootElement));
} else {
  void Promise.all([import('./App.js'), import('./styles.css')]).then(([{ App }]) => {
    createRoot(rootElement).render(<App />);
  });
}
