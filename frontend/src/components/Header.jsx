function Header() {
  return (
    <header className="site-header">
      <div className="header-container">

        <a href="#top" className="brand">
          <img
            src="/favicon.svg"
            alt=""
            width="32"
            height="32"
          />
          <span>Drishti</span>
        </a>

        <nav className="header-nav" aria-label="Primary navigation">
          <a href="#detector">Detector</a>
          <a href="#how-it-works">How It Works</a>
        </nav>

        <a
          className="github-link"
          href="https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector"
          target="_blank"
          rel="noopener noreferrer"
        >
          GitHub
        </a>

      </div>
    </header>
  )
}

export default Header