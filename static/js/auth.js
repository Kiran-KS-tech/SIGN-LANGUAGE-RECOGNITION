/**
 * SignAssist AI - Shared Client-Side Authentication & Session Manager
 * Synchronizes user state across all pages using localStorage and updates navbar UI.
 */
(function () {
  const STORAGE_KEY = "signassist_user";

  function getUser() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && parsed.user_id ? parsed : null;
    } catch {
      return null;
    }
  }

  function setUser(user) {
    if (user) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(user));
    } else {
      localStorage.removeItem(STORAGE_KEY);
    }
  }

  function logout() {
    localStorage.removeItem(STORAGE_KEY);
    window.location.href = "/login";
  }

  function getUserId() {
    const user = getUser();
    return user ? user.user_id : 2;
  }

  function renderNavAuth() {
    const navActions = document.querySelector(".nav-actions");
    if (!navActions) return;

    const user = getUser();
    navActions.innerHTML = "";

    const badge = document.createElement("span");
    badge.id = "user-badge";
    badge.className = "badge";

    if (user) {
      badge.textContent = `👤 ${user.username} (${user.role || "User"})`;
      navActions.appendChild(badge);

      const logoutBtn = document.createElement("button");
      logoutBtn.type = "button";
      logoutBtn.id = "logout-btn";
      logoutBtn.className = "btn btn-secondary btn-sm";
      logoutBtn.textContent = "Logout";
      logoutBtn.addEventListener("click", logout);
      navActions.appendChild(logoutBtn);
    } else {
      badge.textContent = "Guest Mode";
      navActions.appendChild(badge);

      const loginLink = document.createElement("a");
      loginLink.href = "/login";
      loginLink.className = "btn btn-secondary btn-sm";
      loginLink.id = "auth-btn";
      loginLink.textContent = "Login";
      navActions.appendChild(loginLink);

      const regLink = document.createElement("a");
      regLink.href = "/register";
      regLink.className = "btn btn-primary btn-sm";
      regLink.id = "reg-nav-btn";
      regLink.textContent = "Register";
      navActions.appendChild(regLink);
    }
  }

  window.SignAssistAuth = {
    getUser,
    setUser,
    logout,
    getUserId,
    renderNavAuth,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", renderNavAuth);
  } else {
    renderNavAuth();
  }
})();
