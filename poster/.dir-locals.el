;; Rebuild the poster (export + LaTeX) in the background each time poster.org is
;; saved; see autobuild.el. Emacs asks before running this: answer `!' to trust
;; it permanently for this directory.
((org-mode
  . ((eval . (progn
               (load (expand-file-name
                      "autobuild.el"
                      (locate-dominating-file default-directory "autobuild.el"))
                     nil t)
               (add-hook 'after-save-hook #'poster-autobuild nil t))))))
