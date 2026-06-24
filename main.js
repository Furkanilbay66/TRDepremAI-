// PRELOADER
window.addEventListener("load", function () {
  const preloader = document.getElementById("preloader");
  preloader.classList.add("hidden");
  setTimeout(() => preloader.remove(), 800);

  if (typeof AOS !== "undefined") {
    AOS.init({
      duration: 800,
      once: true,
      offset: 100,
    });
  }
});

// NAVBAR SCROLL
window.addEventListener("scroll", function () {
  const navbar = document.getElementById("navbar");
  if (window.scrollY > 50) {
    navbar.classList.add("scrolled");
  } else {
    navbar.classList.remove("scrolled");
  }
});

// HAMBURGER
document.getElementById("hamburger")?.addEventListener("click", function () {
  document.querySelector(".nav-menu").classList.toggle("active");
});

// THEME TOGGLE
document.addEventListener("DOMContentLoaded", function () {
  const themeBtn = document.getElementById("themeToggle");
  const html = document.documentElement;
  const saved = localStorage.getItem("theme") || "dark";

  html.setAttribute("data-theme", saved);
  updateIcon(saved);

  themeBtn.addEventListener("click", function () {
    const current = html.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", next);
    localStorage.setItem("theme", next);
    updateIcon(next);
  });

  function updateIcon(theme) {
    const icon = themeBtn.querySelector("i");
    icon.className = theme === "dark" ? "fas fa-moon" : "fas fa-sun";
  }
});

// NOTIFICATION
function showNotification(message, type = "info") {
  const colors = {
    info: "var(--primary)",
    success: "var(--success)",
    error: "var(--danger)",
    warning: "var(--warning)",
  };

  const notification = document.createElement("div");
  notification.style.cssText = `
        position: fixed;
        bottom: 24px;
        right: 24px;
        padding: 16px 24px;
        background: var(--bg-secondary);
        color: var(--text-primary);
        border-radius: var(--radius-sm);
        border-left: 4px solid ${colors[type] || colors.info};
        box-shadow: var(--shadow);
        z-index: 9999;
        font-weight: 500;
        animation: slideIn 0.5s ease;
        max-width: 400px;
    `;
  notification.textContent = message;
  document.body.appendChild(notification);

  setTimeout(() => {
    notification.style.animation = "slideOut 0.5s ease forwards";
    setTimeout(() => notification.remove(), 500);
  }, 3000);
}

// ANIMATIONS
const style = document.createElement("style");
style.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    @keyframes slideOut {
        from { transform: translateX(0); opacity: 1; }
        to { transform: translateX(100%); opacity: 0; }
    }
`;
document.head.appendChild(style);
