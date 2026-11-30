# APPEND this block to vam-portal/deploy/oci/Caddyfile — purely additive, never edit the existing
# site blocks. Replace ALLOWED_ADDRESSES with the public addresses (or ranges) that may reach the
# SQL agent, separated by spaces, for example:  203.0.113.7 198.51.100.0/24
# Add it only once cookbook-sql-app is running (a site with no upstream makes Caddy request a
# certificate for nothing, and Let's Encrypt rate-limits per hostname).
# Then run Actions -> "SQL agent: Caddy site" (this repo) to validate and reload Caddy.
# Revert = delete this block and reload.
#
# Two barriers: Caddy answers only the known addresses, and the app asks every one of them to sign
# in with a name and a password. An address outside the list gets 403 and never reaches the app.

sql.161-33-9-182.sslip.io {
	@known remote_ip ALLOWED_ADDRESSES
	handle @known {
		redir / /sql/
		reverse_proxy cookbook-sql-app:7810 {
			# The answer of a question is a live event stream: pass each event on at once.
			flush_interval -1
		}
	}
	handle {
		respond "This address is not allowed." 403
	}
	log {
		output stdout
		format console
	}
}
