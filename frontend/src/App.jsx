import Header from './components/Header'
import './App.css'

function App() {
  return (
    <div id="top">
      <Header />

      <main id="detector">
        <h1>AI-Generated Image Detector</h1>
        <p>Upload an image to analyze whether it is AI-generated.</p>
      </main>
    </div>
  )
}

export default App