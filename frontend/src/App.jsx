import React from 'react';
import AdminPanel from './components/AdminPanel'; // Sprawdź, czy ścieżka się zgadza
import ChatWidget from './components/ChatWidget'; // Sprawdź, czy ścieżka się zgadza

export default function App() {
  // Sprawdzamy adres URL wpisany w przeglądarce
  const isAdminRoute = window.location.pathname.replace(/\/$/, '') === '/admin';
  
  // 1. WIDOK ADMINISTRATORA
  if (isAdminRoute) {
    return (
      <div className="min-h-screen bg-slate-100 py-8">
        <AdminPanel />
      </div>
    );
  }

  // 2. WIDOK KLIENTA (domyślny adres na root)
  return (
    <div className="min-h-screen bg-slate-50 flex flex-col items-center justify-center p-6 text-center">
      <div className="max-w-lg">
        <span className="text-xs font-semibold uppercase tracking-widest text-indigo-500">
          Środowisko demonstracyjne
        </span>
        <h1 className="text-3xl font-bold text-slate-800 mt-2 mb-3">
          Przykładowa strona firmowa
        </h1>
      </div>

      {/* WIDŻET CZATU */}
      <ChatWidget />
    </div>
  );
}
