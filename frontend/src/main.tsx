import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import InspectionDemo from './InspectionDemo';
import { PreferencesProvider } from './preferences';
import './styles.css';

const Screen = window.location.pathname === '/inspect' ? InspectionDemo : App;

createRoot(document.getElementById('root')!).render(
  <React.StrictMode><PreferencesProvider><Screen /></PreferencesProvider></React.StrictMode>,
);
