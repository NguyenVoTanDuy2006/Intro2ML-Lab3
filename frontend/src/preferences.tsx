import { createContext, useContext, useState } from 'react';
import type { ReactNode } from 'react';
import { messages } from './messages';
import type { MessageKey } from './messages';

type Language = 'vi' | 'en';
type Theme = 'light' | 'dark';
type MessageValues = Record<string, string | number>;
type Translate = (key: MessageKey, values?: MessageValues) => string;
type Preferences = { language: Language; theme: Theme };

const storageKey = 'lab3.preferences.v1';
const root = document.documentElement;

function applyPreferences({ language, theme }: Preferences) {
  root.lang = language;
  root.dataset.theme = theme;
  document.title = messages[language].appName;
}

function translate(language: Language): Translate {
  return (key, values = {}) => messages[language][key].replace(
    /\{(\w+)\}/g, (placeholder, name: string) => String(values[name] ?? placeholder),
  );
}

const translators = { vi: translate('vi'), en: translate('en') };
const PreferencesContext = createContext<{
  preferences: Preferences;
  updatePreferences: (change: Partial<Preferences>) => void;
  t: Translate;
} | null>(null);

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [preferences, setPreferences] = useState<Preferences>(() => ({
    language: root.lang === 'en' ? 'en' : 'vi',
    theme: root.dataset.theme === 'dark' ? 'dark' : 'light',
  }));
  function updatePreferences(change: Partial<Preferences>) {
    const next = { ...preferences, ...change };
    applyPreferences(next);
    setPreferences(next);
    try { localStorage.setItem(storageKey, JSON.stringify(next)); }
    catch { /* Preferences still apply for the current page. */ }
  }
  const { language } = preferences;
  return <PreferencesContext.Provider value={{
    preferences, updatePreferences, t: translators[language],
  }}>{children}</PreferencesContext.Provider>;
}

export function usePreferences() {
  const context = useContext(PreferencesContext);
  if (!context) throw new Error('Missing PreferencesProvider');
  return context;
}

export function LocalizedText({ message, values }: { message: MessageKey; values?: MessageValues }) {
  return <span className="localized-size">
    <span lang="vi">{translators.vi(message, values)}</span>
    <span lang="en">{translators.en(message, values)}</span>
  </span>;
}

function PreferenceSwitch({ label, checked, onChange, children }: {
  label: string; checked: boolean; onChange: (checked: boolean) => void; children: ReactNode;
}) {
  return <label className="preference-switch">
    <input
      className="sr-only"
      type="checkbox"
      role="switch"
      aria-label={label}
      checked={checked}
      onChange={event => onChange(event.currentTarget.checked)}
    />
    <span className="preference-switch-track" aria-hidden="true"/>
    <span aria-hidden="true">{children}</span>
  </label>;
}

export function PreferenceControls() {
  const { preferences, updatePreferences, t } = usePreferences();
  const english = preferences.language === 'en';
  const darkMode = preferences.theme === 'dark';
  return <div className="preferences">
    <PreferenceSwitch label={t('englishInterface')} checked={english} onChange={checked => updatePreferences({ language: checked ? 'en' : 'vi' })}>
      <LocalizedText message="languageName" />
    </PreferenceSwitch>
    <PreferenceSwitch label={t('darkMode')} checked={darkMode} onChange={checked => updatePreferences({ theme: checked ? 'dark' : 'light' })}>
      <LocalizedText message={darkMode ? 'darkThemeStatus' : 'lightThemeStatus'} />
    </PreferenceSwitch>
  </div>;
}
