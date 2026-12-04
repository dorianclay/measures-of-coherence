;;; export.el --- Export poster.org to poster.tex without any personal Emacs config.  -*- lexical-binding: t; -*-
;; Run from the repo with `make tex', which calls:
;;   emacs -Q --batch -l export.el
;; Uses the Org bundled with Emacs (tested with Org 9.6). Every poster setting
;; lives in poster.org, beamerthemeicmlposter.sty and this file, not in a
;; personal Emacs config.

(require 'ox-beamer)
(require 'oc)
(require 'oc-biblatex)

(defconst poster-dir
  (file-name-directory (or load-file-name buffer-file-name))
  "The poster directory.")

;; LuaLaTeX, for the theme's fontspec fonts. poster.org says pdflatex so that its
;; in-buffer previews work; switch the keyword in Org's export copy of the
;; buffer (the file itself is untouched).
(add-hook 'org-export-before-processing-hook
          (lambda (_backend)
            (goto-char (point-min))
            (when (re-search-forward "^#\\+LATEX_COMPILER:.*$" nil t)
              (replace-match "#+LATEX_COMPILER: lualatex" t t))))

;;; Citations
;; poster.org cites with Org's [cite:@key]; `#+cite_export: biblatex
;; numeric-comp' there picks the style. The rest of biblatex's options:
;; numbered in order of first use, initials, at most three authors per entry.
(setq org-cite-biblatex-options
      "backend=biber,sorting=none,giveninits=true,maxbibnames=3,doi=false,isbn=false,url=false"
      ;; Only the poster's own #+bibliography, never a global one.
      org-cite-global-bibliography nil)

;; Org writes \addbibresource with the .bib file's absolute path, which only
;; builds on this machine. Make paths inside the poster directory relative.
(add-to-list 'org-export-filter-final-output-functions
             (lambda (output _backend _info)
               (replace-regexp-in-string
                (concat "\\\\addbibresource\\(\\[[^]]*\\]\\)?{"
                        (regexp-quote (expand-file-name poster-dir)))
                "\\\\addbibresource\\1{" output t)))

(defconst poster-bib-source
  (expand-file-name (or (getenv "BIB_SOURCE") "~/org/references.bib"))
  "Bibliography to copy missing entries from (the Zotero export).")

(defun poster--bib-keys (file)
  "Citation keys of the entries in bibliography FILE."
  (with-temp-buffer
    (insert-file-contents file)
    (let (keys)
      (while (re-search-forward "^@[[:alpha:]]+{\\([^,[:space:]]+\\)," nil t)
        (push (match-string 1) keys))
      keys)))

(defun poster--cited-keys (file)
  "Keys cited with [cite...] in Org FILE."
  (with-temp-buffer
    (insert-file-contents file)
    ;; Skip comment lines ("# ..."), not keyword lines like #+CAPTION.
    (flush-lines "^[ \t]*#\\( \\|$\\)")
    (goto-char (point-min))
    (let (keys)
      (while (re-search-forward "\\[cite[^]:]*:\\([^]]*\\)\\]" nil t)
        (let ((refs (match-string 1)))
          (dolist (m (split-string refs ";"))
            (when (string-match "@\\([^][;[:space:]]+\\)" m)
              (cl-pushnew (match-string 1 m) keys :test #'string=)))))
      (nreverse keys))))

(defun poster--sync-bib (org bib)
  "Copy entries cited in ORG but missing from BIB in from `poster-bib-source'."
  (let* ((missing (cl-set-difference (poster--cited-keys org)
                                     (poster--bib-keys bib) :test #'string=))
         (found nil))
    (when missing
      (if (not (file-readable-p poster-bib-source))
          (message "export.el: not in references.bib, and no %s to copy from: %s"
                   poster-bib-source (string-join missing ", "))
        (with-temp-buffer
          (insert-file-contents poster-bib-source)
          (dolist (key missing)
            (goto-char (point-min))
            (when (re-search-forward
                   (concat "^@[[:alpha:]]+{" (regexp-quote key) ",") nil t)
              (let ((start (match-beginning 0)))
                (when (re-search-forward "^}" nil t)
                  (push (cons key (buffer-substring start (point))) found))))))
        (when found
          (with-temp-buffer
            (insert-file-contents bib)
            (goto-char (point-max))
            (dolist (entry (nreverse found))
              (insert "\n" (cdr entry) "\n"))
            (write-region nil nil bib))
          (message "export.el: copied into references.bib: %s"
                   (string-join (mapcar #'car found) ", ")))
        (let ((absent (cl-set-difference missing (mapcar #'car found)
                                         :test #'string=)))
          (when absent
            (message "export.el: cited but in neither bibliography: %s"
                     (string-join absent ", "))))))))

(let ((default-directory poster-dir)
      (make-backup-files nil))
  (poster--sync-bib (expand-file-name "poster.org" poster-dir)
                    (expand-file-name "references.bib" poster-dir))
  (with-current-buffer (find-file-noselect (expand-file-name "poster.org" poster-dir))
    (org-beamer-export-to-latex)))
