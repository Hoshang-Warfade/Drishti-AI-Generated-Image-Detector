import { useEffect, useRef } from 'react'

function ImagePreview({ file, onReplace, onRemove }) {
  const imageRef = useRef(null)

  useEffect(() => {
    const imageElement = imageRef.current
    const objectUrl = URL.createObjectURL(file)

    imageElement.src = objectUrl

    return () => {
      imageElement.removeAttribute('src')
      URL.revokeObjectURL(objectUrl)
    }
  }, [file])

  return (
    <div className="image-preview">

      <div className="image-preview-frame">
        <img
          ref={imageRef}
          alt="Selected image preview"
        />
      </div>

      <div className="preview-file-info">

        <div className="preview-file-icon">
          <span
            className="material-symbols-outlined"
            aria-hidden="true"
          >
            image
          </span>
        </div>

        <div className="preview-file-details">
          <p className="preview-file-name">
            {file.name}
          </p>

          <p className="preview-file-size">
            {(file.size / (1024 * 1024)).toFixed(2)} MiB
          </p>
        </div>

        {onReplace && onRemove && (
          <div className="preview-controls">

            <button
              type="button"
              className="secondary-button"
              onClick={onReplace}
            >
              Replace
            </button>

            <button
              type="button"
              className="remove-image-button"
              onClick={onRemove}
              aria-label="Remove image"
              title="Remove image"
            >
              <span
                className="material-symbols-outlined"
                aria-hidden="true"
              >
                close
              </span>
            </button>

          </div>
        )}

      </div>

    </div>
  )
}

export default ImagePreview