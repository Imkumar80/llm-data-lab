# Security

Agent logs can hold secrets, so please report security problems privately.

On GitHub, open the **Security** tab of this repository and choose **Report a vulnerability**. Describe the problem and how to repeat it with made-up data. Do not open a public issue, and do not send real logs or secrets.

Only the latest version on `main` gets fixes.

## What to expect from the tool

- The studio listens on your computer only, and needs the token in the address it prints. It copies your log to a private folder and deletes that copy when it stops.
- Secrets are found by known patterns. Some will be missed, so check the files before you share them.
- Text from a log is shown as plain text and never run.
