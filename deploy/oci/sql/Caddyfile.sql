# APPEND this block to vam-portal/deploy/oci/Caddyfile — purely additive, never edit the existing
# site blocks. Add it only once cookbook-sql-app is running (a site with no upstream makes Caddy
# request a certificate for nothing, and Let's Encrypt rate-limits per hostname).
# Then run Actions -> "SQL agent: Caddy site" (this repo) to validate and reload Caddy.
# Revert = delete this block and reload.
#
# The site is open to the internet (the owner's decision, 2026-11-30). The barrier is the app's own
# sign-in: named users only, a password of 10 characters or more, and a 5 minute wait after 5 wrong
# passwords. Nothing but the sign-in page and the sign-in call answers without a session.

sql.161-33-9-182.sslip.io {
	redir / /sql/
	reverse_proxy cookbook-sql-app:7810 {
		# The answer of a question is a live event stream: pass each event on at once.
		flush_interval -1
	}
	log {
		output stdout
		format console
	}
}
