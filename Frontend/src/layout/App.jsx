import React, { useState, useRef, useEffect, useCallback } from "react";
import {
  BrowserRouter as Router,
  Routes,
  Route,
  Link,
  NavLink,
} from "react-router-dom";
import TrainModels from "../TrainModels";
import BattleArena from "../pages/BattleArena";
import DataEfficiencyLab from "../pages/DataEfficiencyLab";
import CatDogTraining from "../pages/CatDogTraining";
import CatDogPrediction from "../pages/CatDogPrediction";
import FaceRegistration from "../pages/FaceRegistration";
import FacePrediction from "../pages/FacePrediction";
import Home from "../pages/Home";

const App = () => {
  const [openDropdown, setOpenDropdown] = useState(null);
  const timeoutRef = useRef(null);
  const navRef = useRef(null);

  // Toggle dropdown on click — stays open for 3 seconds then auto-closes
  const toggleDropdown = useCallback((name) => {
    if (timeoutRef.current) clearTimeout(timeoutRef.current);
    setOpenDropdown((prev) => {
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
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, [closeDropdown]);

  // Cleanup timeout on unmount
  useEffect(
    () => () => {
      if (timeoutRef.current) clearTimeout(timeoutRef.current);
    },
    [],
  );

  return (
    <Router>
      {/* Background quantum animation */}
      <div className="css-3d-quantum">
        <div className="core"></div>
        <div className="orbit orbit-1">
          <div className="orbit-inner">
            <div className="electron"></div>
          </div>
        </div>
        <div className="orbit orbit-2">
          <div
            className="orbit-inner"
            style={{ animationDuration: "6s", animationDirection: "reverse" }}
          >
            <div
              className="electron"
              style={{
                boxShadow: "0 0 20px 5px #10b981",
                background: "#a7f3d0",
              }}
            ></div>
          </div>
        </div>
        <div className="orbit orbit-3">
          <div className="orbit-inner" style={{ animationDuration: "10s" }}>
            <div
              className="electron"
              style={{
                boxShadow: "0 0 20px 5px #8b5cf6",
                background: "#ddd6fe",
              }}
            ></div>
          </div>
        </div>
        <div className="css-stars"></div>
      </div>

      {/* Navigation */}
      <nav className="main-nav" ref={navRef}>
        {/* Home */}
        <NavLink
          to="/"
          className={({ isActive }) =>
            `nav-home-link ${isActive ? "nav-home-link-active" : ""}`
          }
          end
          onClick={closeDropdown}
        >
           Home
        </NavLink>

        <div className="nav-divider-v" />

        {/* MNIST Dropdown */}
        <div
          className={`nav-dropdown ${openDropdown === "mnist" ? "nav-dropdown-open" : ""}`}
        >
          <span
            className="nav-dropdown-trigger"
            onClick={() => toggleDropdown("mnist")}
          >
            MNIST <span className="dropdown-chevron">▼</span>
          </span>
          <div className="nav-dropdown-menu">
            <NavLink
              to="/train"
              className={({ isActive }) =>
                `nav-sub-link ${isActive ? "nav-sub-link-active" : ""}`
              }
              onClick={closeDropdown}
            >
               Training
            </NavLink>
            <NavLink
              to="/arena"
              className={({ isActive }) =>
                `nav-sub-link ${isActive ? "nav-sub-link-active" : ""}`
              }
              onClick={closeDropdown}
            >
               Predictions
            </NavLink>
            <NavLink
              to="/lab"
              className={({ isActive }) =>
                `nav-sub-link ${isActive ? "nav-sub-link-active" : ""}`
              }
              onClick={closeDropdown}
            >
              Data Lab
            </NavLink>
          </div>
        </div>

        <div className="nav-divider-v" />

        {/* CAT & DOG Dropdown */}
        <div
          className={`nav-dropdown ${openDropdown === "catdog" ? "nav-dropdown-open" : ""}`}
        >
          <span
            className="nav-dropdown-trigger nav-dropdown-trigger--catdog"
            onClick={() => toggleDropdown("catdog")}
          >
             CAT & DOG <span className="dropdown-chevron">▼</span>
          </span>
          <div className="nav-dropdown-menu">
            <NavLink
              to="/catdog-train"
              className={({ isActive }) =>
                `nav-sub-link nav-sub-link--catdog ${isActive ? "nav-sub-link-active" : ""}`
              }
              onClick={closeDropdown}
            >
               Training
            </NavLink>
            <NavLink
              to="/catdog-predict"
              className={({ isActive }) =>
                `nav-sub-link nav-sub-link--catdog ${isActive ? "nav-sub-link-active" : ""}`
              }
              onClick={closeDropdown}
            >
               Predictions
            </NavLink>
          </div>
        </div>

        <div className="nav-divider-v" />

        {/* FACE MODEL Dropdown */}
        <div
          className={`nav-dropdown ${openDropdown === "face" ? "nav-dropdown-open" : ""}`}
        >
          <span
            className="nav-dropdown-trigger nav-dropdown-trigger--face"
            onClick={() => toggleDropdown("face")}
          >
             FACE MODEL <span className="dropdown-chevron">▼</span>
          </span>
          <div className="nav-dropdown-menu">
            <NavLink
              to="/face-register"
              className={({ isActive }) =>
                `nav-sub-link nav-sub-link--face ${isActive ? "nav-sub-link-active" : ""}`
              }
              onClick={closeDropdown}
            >
               Training
            </NavLink>
            <NavLink
              to="/face-predict"
              className={({ isActive }) =>
                `nav-sub-link nav-sub-link--face ${isActive ? "nav-sub-link-active" : ""}`
              }
              onClick={closeDropdown}
            >
               Predictions
            </NavLink>
          </div>
        </div>
      </nav>

      {/* Page content */}
      <div className="page-container animate-in">
        <Routes>
          {/* Home */}
          {/* <Route path="/" element={
            <div className="home-hero">
              <div className="hero-content">
                <h1 className="gradient-text">Quantum Batching Application</h1>
                <p>
                  Welcome to the Ignite Quantum Lab. Explore the boundaries of Quantum Machine Learning
                  compared to Classical Neural Networks — from MNIST digit recognition to Cat vs Dog classification
                  and Face Recognition.
                </p>
                <div style={{ display: 'flex', gap: '14px', flexWrap: 'wrap', justifyContent: 'center', marginTop: '1.5rem' }}>
                  <Link to="/arena" className="btn btn-primary btn-large" style={{ fontSize: '1.1rem', padding: '0.9rem 2rem' }}>
                    ⚔️ Battle Arena
                  </Link>
                  <Link to="/catdog-predict" className="btn btn-large" style={{
                    fontSize: '1.1rem', padding: '0.9rem 2rem',
                    background: 'linear-gradient(135deg, #7c3aed, #a78bfa)', color: 'white',
                    border: 'none', borderRadius: '8px', cursor: 'pointer',
                    boxShadow: '0 4px 15px rgba(124,58,237,0.3)',
                    fontWeight: '600',
                  }}>
                    🐾 Cat vs Dog
                  </Link>
                  <Link to="/face-register" className="btn btn-large" style={{
                    fontSize: '1.1rem', padding: '0.9rem 2rem',
                    background: 'linear-gradient(135deg, #0891b2, #06b6d4)', color: 'white',
                    border: 'none', borderRadius: '8px', cursor: 'pointer',
                    boxShadow: '0 4px 15px rgba(8,145,178,0.3)',
                    fontWeight: '600',
                  }}>
                    👤 Face Recognition
                  </Link>
                </div>
              </div>
            </div>
          } /> */}

          <Route path="/" element={<Home />} />

          {/* MNIST routes */}
          <Route path="/arena" element={<BattleArena />} />
          <Route path="/train" element={<TrainModels />} />
          <Route path="/lab" element={<DataEfficiencyLab />} />

          {/* Cat/Dog routes */}
          <Route path="/catdog-train" element={<CatDogTraining />} />
          <Route path="/catdog-predict" element={<CatDogPrediction />} />

          {/* Face Recognition routes */}
          <Route path="/face-register" element={<FaceRegistration />} />
          <Route path="/face-predict" element={<FacePrediction />} />

          {/* Legacy redirect for /catdog → prediction page */}
          <Route path="/catdog" element={<CatDogPrediction />} />
        </Routes>
      </div>
    </Router>
  );
};

export default App;
