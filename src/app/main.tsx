/// <reference types="vite/client" />
import { createRoot } from 'react-dom/client';
import { App } from './App.js';
import './styles.css';

const rootElement = document.getElementById('root');
if (!rootElement) {
  throw new Error('#root not found in index.html');
}

createRoot(rootElement).render(<App />);
