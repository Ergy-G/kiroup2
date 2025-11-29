import React, { useState, useEffect, createContext } from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { MessageCircle } from 'lucide-react';
import Home from './pages/Home';
import Results from './pages/Results';
import Settings from './pages/Settings';
import WelcomeScreen from './components/WelcomeScreen';
import VoiceChat from './components/VoiceChat';

// Create context for child's name
export const NameContext = createContext();

function App() {
  const [childName, setChildName] = useState(null);
  const [showWelcome, setShowWelcome] = useState(true);
  const [showChat, setShowChat] = useState(false);

  useEffect(() => {
    // Check if name exists in localStorage
    const storedName = localStorage.getItem('kidpot_child_name');
    if (storedName) {
      setChildName(storedName);
      setShowWelcome(false);
    }
  }, []);

  const handleNameSubmit = (name) => {
    setChildName(name);
    localStorage.setItem('kidpot_child_name', name);
    setShowWelcome(false);
  };

  if (showWelcome) {
    return <WelcomeScreen onNameSubmit={handleNameSubmit} />;
  }

  return (
    <NameContext.Provider value={childName}>
      <Router>
        <div className="min-h-screen bg-kid-bg font-kid text-gray-800 relative">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/results" element={<Results />} />
            <Route path="/settings" element={<Settings />} />
          </Routes>

          {/* Global Chat Button */}
          <button
            onClick={() => setShowChat(true)}
            className="fixed bottom-8 right-8 bg-gradient-to-r from-indigo-500 via-purple-500 to-pink-500 text-white p-5 rounded-full shadow-2xl hover:scale-110 hover:rotate-6 transition-all duration-300 z-40 border-4 border-white animate-bounce-slow"
          >
            <MessageCircle size={36} strokeWidth={2.5} />
          </button>

          {/* Global Voice Chat */}
          {showChat && <VoiceChat onClose={() => setShowChat(false)} childName={childName} />}
        </div>
      </Router>
    </NameContext.Provider>
  );
}

export default App;
