import React, { useState, useEffect, useRef } from 'react';
import Logo from './components/Logo';
import LoadingMessage from './components/LoadingMessage';
import MessageBubble from './components/MessageBubble';

interface Message {
  id: string;
  type: 'user' | 'ai' | 'error';
  content: string;
  timestamp: Date;
}

interface ChatResponse {
  response: string;
  error: boolean;
}

const App: React.FC = () => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputValue, setInputValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isClearing, setIsClearing] = useState(false);
  const [isOnline, setIsOnline] = useState(true);
  const chatContainerRef = useRef<HTMLDivElement>(null);
  const requestControllerRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef(0);

  useEffect(() => {
    // Clear any stored chat history on app load/refresh
    localStorage.removeItem('chatMessages');
    localStorage.removeItem('chatHistory');
    sessionStorage.removeItem('chatMessages');
    sessionStorage.removeItem('chatHistory');
    
    // Add welcome message
    const welcomeMessage: Message = {
      id: 'welcome',
      type: 'ai',
      content: `Hello! I'm your INCF KnowledgeSpace assistant. I can help you discover and explore neuroscience datasets.

Try asking me something like:
• "Brain imaging"
• "EEG data "
• "fMRI"
• "cognitive neuroscience"`,
      timestamp: new Date()
    };
    setMessages([welcomeMessage]);

    // Check API health
    checkApiHealth();

    const handleOnline = () => {
      checkApiHealth();
    };
    const handleOffline = () => setIsOnline(false);

    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const checkApiHealth = async () => {
    try {
      const response = await fetch('/api/health');
      setIsOnline(response.ok);
    } catch (error) {
      setIsOnline(false);
    }
  };

  const scrollToBottom = () => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  };

  const formatTime = (date: Date): string => {
    return date.toLocaleTimeString('en-US', { 
      hour: '2-digit', 
      minute: '2-digit',
      hour12: true 
    });
  };

  const sendMessage = async () => {
    if (!inputValue.trim() || isLoading) return;

    const query = inputValue.trim();
    const userMessage: Message = {
      id: Date.now().toString(),
      type: 'user',
      content: query,
      timestamp: new Date()
    };

    setMessages(prev => [...prev, userMessage]);
    setInputValue('');
    setIsLoading(true);

    const requestId = ++requestIdRef.current;
    const controller = new AbortController();
    requestControllerRef.current = controller;
    const timeoutId = window.setTimeout(() => controller.abort(), 30_000);

    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ query }),
        signal: controller.signal
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data: ChatResponse = await response.json();
      if (requestId !== requestIdRef.current) return;

      const aiMessage: Message = {
        id: (Date.now() + 1).toString(),
        type: data.error ? 'error' : 'ai',
        content: data.response,
        timestamp: new Date()
      };

      setMessages(prev => [...prev, aiMessage]);
    } catch (error) {
      if (requestId !== requestIdRef.current) return;

      const errorMessage: Message = {
        id: (Date.now() + 1).toString(),
        type: 'error',
        content: controller.signal.aborted
          ? 'Your request timed out. Please try again with a shorter query.'
          : 'Sorry, I encountered an error while processing your request. Please check your connection and try again.',
        timestamp: new Date()
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      window.clearTimeout(timeoutId);
      if (requestId === requestIdRef.current) {
        requestControllerRef.current = null;
        setIsLoading(false);
      }
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const clearChat = async () => {
    requestIdRef.current += 1;
    requestControllerRef.current?.abort();
    requestControllerRef.current = null;
    setIsLoading(false);
    setIsClearing(true);
    setMessages(prev => prev.filter(msg => msg.id === 'welcome'));

    try {
      const response = await fetch('/api/session/reset', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ session_id: 'default' })
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
    } catch (error) {
      const errorMessage: Message = {
        id: `clear-error-${Date.now()}`,
        type: 'error',
        content: 'Your chat was cleared on this page, but the server session could not be reset. Please try clearing again before continuing.',
        timestamp: new Date()
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsClearing(false);
    }
  };

  return (
    <div className="app-container">
      <div className="main-layout">
        {/* Header */}
        <header className="header-section">
          <div className="header-content">
            <div className="brand-section">
              <Logo className="brand-logo" />
              <div className="brand-text">
                <h1 className="brand-title">KnowledgeSpace AI</h1>
                <p className="brand-subtitle">Neuroscience Dataset Search Assistant</p>
              </div>
            </div>
            <div className="header-actions">
              <div className="status-indicator">
                <div className={`status-dot ${isOnline ? 'online' : 'offline'}`}></div>
                <span className="status-text">{isOnline ? 'Connected' : 'Disconnected'}</span>
              </div>
              <button 
                className="action-btn clear-btn" 
                onClick={clearChat}
                title="Clear conversation"
                disabled={isClearing}
              >
                <i className="fas fa-broom"></i>
              </button>
            </div>
          </div>
        </header>

        {/* Chat Messages Container */}
        <main 
          className="chat-container" 
          ref={chatContainerRef}
        >
          <div className="messages-wrapper">
            {messages.map((message) => (
              <MessageBubble
                key={message.id}
                message={message}
                formatTime={formatTime}
              />
            ))}
            
            {/* Loading indicator */}
            {isLoading && <LoadingMessage />}
          </div>
        </main>

        {/* Input Area */}
        <footer className="input-section">
          <div className="input-container">
            <div className="input-wrapper">
              <input 
                type="text" 
                className="message-input" 
                placeholder="Ask about neuroscience datasets, brain imaging data, or research topics..."
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={isLoading || isClearing}
              />
              <button 
                className={`send-button ${isLoading || isClearing || !inputValue.trim() ? 'disabled' : ''}`}
                type="button" 
                onClick={sendMessage} 
                disabled={isLoading || isClearing || !inputValue.trim()}
              >
                {isLoading ? (
                  <i className="fas fa-spinner fa-spin"></i>
                ) : (
                  <i className="fas fa-paper-plane"></i>
                )}
              </button>
            </div>
            <div className="input-footer">
              <i className="fas fa-info-circle"></i>
              <span>Powered by INCF KnowledgeSpace API - Neuroscience datasets</span>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
};

export default App;
