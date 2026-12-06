function Footer() {
  return (
    <footer className="site-footer">
      <div className="footer-container">

        <div className="footer-grid">

          <div className="footer-intro">
            <a href="#top" className="footer-brand">
              <img
                src="/favicon.svg"
                alt=""
                width="32"
                height="32"
              />
              <span>Drishti</span>
            </a>

            <p className="footer-tagline">
              Look beyond the image.
            </p>

            <p>
              An independent deep learning project for
              detecting potentially AI-generated images.
            </p>
          </div>

          <div className="footer-navigation">
            <h3>Explore</h3>

            <nav
              className="footer-links"
              aria-label="Footer navigation"
            >
              <a href="#detector">Image Detector</a>

              <a href="#how-it-works">How It Works</a>

              <a
                href="https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector"
                target="_blank"
                rel="noopener noreferrer"
              >
                Source Code
              </a>

              <a
                href="https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector/tree/main/docs"
                target="_blank"
                rel="noopener noreferrer"
              >
                Project Documentation
              </a>
            </nav>
          </div>

          <div className="footer-responsible-use">
            <h3>Responsible Use</h3>

            <p>
              Predictions may be incorrect. Results should
              not be considered definitive proof of
              image authenticity.
            </p>
          </div>

        </div>

        <div className="footer-bottom">
          <p>
            Designed and developed by{' '}
            <a
              href="https://github.com/Hoshang-Warfade"
              target="_blank"
              rel="noopener noreferrer"
            >
              Hoshang Warfade
            </a>
          </p>

          <a
            className="footer-github"
            href="https://github.com/Hoshang-Warfade/Drishti-AI-Generated-Image-Detector"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub
            <span
              className="material-symbols-outlined"
              aria-hidden="true"
            >
              north_east
            </span>
          </a>
        </div>

      </div>
    </footer>
  )
}

export default Footer