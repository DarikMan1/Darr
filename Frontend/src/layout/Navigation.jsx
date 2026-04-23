import React, { useState, useRef, useEffect, useCallback } from 'react';
import { NavLink } from 'react-router-dom';

const Navigation = () => {
  const [openDropdown, setOpenDropdown] = useState(null);
  const timeoutRef = useRef(null);
  const navRef = useRef(null);

  // Toggle dropdown on click — stays open for 3 seconds then auto-closes
  const toggleDropdown = useCallback((name) => {
    if (timeoutRef.current) clearTimeout(timeoutRef.current);
    setOpenDropdown(prev => {
      const next = prev === name ? null : name;
      if (next) {
        timeoutRef.current = setTimeout(() => setOpenDropdown(null), 3000);
      }
      return next;
    });
  }, []);

  // Close dropdown when clicking a sub-link
  const closeDropdown = useCallback(() => {
    if (timeoutRef.current) clearTimeout(timeoutRef.current);
    setOpenDropdown(null);
  }, []);

  // Close dropdown when clicking outside the nav
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (navRef.current && !navRef.current.contains(e.target)) {
        closeDropdown();
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [closeDropdown]);

  // Cleanup timeout on unmount
  useEffect(() => () => { if (timeoutRef.current) clearTimeout(timeoutRef.current); }, []);

  return (
    <nav className="main-nav" ref={navRef}>
      {/* Home */}
      <NavLink to="/" className={({isActive}) => `nav-home-link ${isActive ? 'nav-home-link-active' : ''}`} end onClick={closeDropdown}>
        🏠 Home
      </NavLink>

      <div className="nav-divider-v" />

      {/* MNIST Dropdown */}
      <div className={`nav-dropdown ${openDropdown === 'mnist' ? 'nav-dropdown-open' : ''}`}>
        <span className="nav-dropdown-trigger" onClick={() => toggleDropdown('mnist')}>
          🧠 MNIST <span className="dropdown-chevron">▼</span>
        </span>
        <div className="nav-dropdown-menu">
          <NavLink to="/train" className={({isActive}) => `nav-sub-link ${isActive ? 'nav-sub-link-active' : ''}`} onClick={closeDropdown}>
            🧪 Training
          </NavLink>
          <NavLink to="/arena" className={({isActive}) => `nav-sub-link ${isActive ? 'nav-sub-link-active' : ''}`} onClick={closeDropdown}>
            ⚔️ Predictions
          </NavLink>
          <NavLink to="/lab" className={({isActive}) => `nav-sub-link ${isActive ? 'nav-sub-link-active' : ''}`} onClick={closeDropdown}>
            🔬 Data Lab
          </NavLink>
        </div>
      </div>

      <div className="nav-divider-v" />

      {/* CAT & DOG Dropdown */}
      <div className={`nav-dropdown ${openDropdown === 'catdog' ? 'nav-dropdown-open' : ''}`}>
        <span className="nav-dropdown-trigger nav-dropdown-trigger--catdog" onClick={() => toggleDropdown('catdog')}>
          🐾 CAT & DOG <span className="dropdown-chevron">▼</span>
        </span>
        <div className="nav-dropdown-menu">
          <NavLink to="/catdog-train" className={({isActive}) => `nav-sub-link nav-sub-link--catdog ${isActive ? 'nav-sub-link-active' : ''}`} onClick={closeDropdown}>
            🧪 Training
          </NavLink>
          <NavLink to="/catdog-predict" className={({isActive}) => `nav-sub-link nav-sub-link--catdog ${isActive ? 'nav-sub-link-active' : ''}`} onClick={closeDropdown}>
            🔍 Predictions
          </NavLink>
        </div>
      </div>

      <div className="nav-divider-v" />

      {/* FACE MODEL Dropdown */}
      <div className={`nav-dropdown ${openDropdown === 'face' ? 'nav-dropdown-open' : ''}`}>
        <span className="nav-dropdown-trigger nav-dropdown-trigger--face" onClick={() => toggleDropdown('face')}>
          👤 FACE MODEL <span className="dropdown-chevron">▼</span>
        </span>
        <div className="nav-dropdown-menu">
          <NavLink to="/face-register" className={({isActive}) => `nav-sub-link nav-sub-link--face ${isActive ? 'nav-sub-link-active' : ''}`} onClick={closeDropdown}>
            🧪 Training
          </NavLink>
          <NavLink to="/face-predict" className={({isActive}) => `nav-sub-link nav-sub-link--face ${isActive ? 'nav-sub-link-active' : ''}`} onClick={closeDropdown}>
            🔍 Predictions
          </NavLink>
        </div>
      </div>
    </nav>
  );
};

export default Navigation;
