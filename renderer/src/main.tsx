import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import { createBrowserBridge } from './browserBridge';
import './styles.css';
import './models.css';
import './mobile.css';

if (!window.ove) window.ove = createBrowserBridge();

createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>);
