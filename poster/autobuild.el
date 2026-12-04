;;; autobuild.el --- Rebuild the poster in the background when poster.org is saved.  -*- lexical-binding: t; -*-
;; Loaded by .dir-locals.el for Org buffers in this directory. On each save it
;; runs `make' (export poster.org -> poster.tex, then latexmk -> build/poster.pdf)
;; asynchronously, with output in the *poster-build* buffer. A save during a
;; build queues one more build instead of interrupting latexmk.

(defvar poster-autobuild--pending nil
  "Non-nil when a save arrived while a build was running.")

(defun poster-autobuild--environment ()
  "`process-environment', with TeX Live's bin directory appended to PATH.
A GUI Emacs on macOS may not inherit the shell's PATH. Appending (not
prepending) keeps any wrapper earlier on PATH, such as one for biber, in front."
  (let ((tex "/Library/TeX/texbin")
        (path (or (getenv "PATH") "")))
    (if (or (not (file-directory-p tex))
            (member tex (split-string path path-separator)))
        process-environment
      (cons (concat "PATH=" path path-separator tex) process-environment))))

(defun poster-autobuild--start (dir)
  "Run `make' in DIR in the background."
  (let ((default-directory dir)
        (process-environment (poster-autobuild--environment)))
    (with-current-buffer (get-buffer-create "*poster-build*")
      (let ((inhibit-read-only t)) (erase-buffer)))
    (make-process
     :name "poster-build"
     :buffer "*poster-build*"
     ;; Run the batch export with this same Emacs binary.
     :command (list "make" (concat "EMACS="
                                   (expand-file-name invocation-name
                                                     invocation-directory)))
     :sentinel
     (lambda (proc _event)
       (when (memq (process-status proc) '(exit signal))
         (if (zerop (process-exit-status proc))
             (message "Poster built: build/poster.pdf")
           (message "Poster build failed; see *poster-build*"))
         (when poster-autobuild--pending
           (setq poster-autobuild--pending nil)
           (poster-autobuild--start dir)))))))

(defun poster-autobuild ()
  "Rebuild the poster after saving poster.org."
  (when (and buffer-file-name
             (string= (file-name-nondirectory buffer-file-name) "poster.org"))
    (if (process-live-p (get-process "poster-build"))
        (setq poster-autobuild--pending t)
      (poster-autobuild--start (file-name-directory buffer-file-name)))))

(provide 'poster-autobuild)
;;; autobuild.el ends here
