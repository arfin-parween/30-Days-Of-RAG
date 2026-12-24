# Zentrova Labs Engineering Guide

This guide explains how the engineering teams at Zentrova Labs build, ship and run software. Zentrova Labs is a fictional company created for the 30 Days of RAG course. The guide is long on purpose: some of its sections are longer than an embedding model can read in one go.

## Development Workflow

Zentrova Labs uses trunk-based development. Everyone works on short-lived branches that are merged into the main branch within two days. Long-running feature branches are discouraged, because they make merges painful and hide work from the rest of the team. Branch names start with the ticket number, for example zl-1423-fix-login, so that every change can be traced back to the request that caused it.

Every change needs a pull request. For services that run in production, a pull request needs two approvals before it can be merged; for internal tools and documentation, one approval is enough. Reviewers are expected to respond within one working day. If a review takes longer than that, the author may ask in the team channel for another reviewer. Authors should keep pull requests small: as a rule of thumb, fewer than 400 changed lines. Large refactors should be split into a series of smaller pull requests that each leave the code in a working state.

When reviewing, focus on correctness, readability and tests, in that order. Style questions are settled by the automatic formatter, not by people. Comments that are suggestions rather than requests should start with "Nit:" so that the author knows they are optional. Approving a pull request means that you understand the change and would be comfortable being paged for it at night.

All code is tested by the continuous integration pipeline, which is called Conveyor. Conveyor runs the unit tests, the linters and a security scan on every push, and the full integration test suite before every merge. A pull request cannot be merged while Conveyor is red. Tests that fail randomly are called flaky tests. A test that fails randomly three times in one week is moved to quarantine automatically, and the team that owns it has ten working days to fix it or delete it.

Deployments to production happen through Conveyor as well. Teams may deploy from Monday to Thursday. Deployments after 15:00 Lisbon time are not allowed, so that there are enough people around if something breaks. Every deployment goes first to five percent of traffic for thirty minutes before it is rolled out to everyone. If the error rate rises during that window, Conveyor rolls the change back without waiting for a human.

New features are released behind feature flags, which are managed in a tool called Toggler. A feature flag must be removed from the code within 60 days after the feature has been switched on for all users, because old flags make the code hard to read and test.

Every year there is a production freeze from 18 December to 3 January. During the freeze no production deployments are allowed, except urgent fixes approved by two staff engineers.

## On-call

Every team that runs a production service takes part in the on-call rotation. An on-call shift lasts one week, from Monday 11:00 to the following Monday 11:00 Lisbon time, and each rotation has at least six engineers so that nobody is on call more than once every six weeks. The handover happens in a short call where the outgoing engineer explains open incidents, recent deployments and anything unusual they noticed during the week.

Alerts are sent by the incident tool, which is called Beacon. Beacon sends alerts to the phone of the engineer on call and escalates to the secondary on-call engineer if nobody acknowledges the alert within 10 minutes. Incidents are classified by severity. P1 means that customers cannot use a core feature, P2 means that a feature is degraded, and P3 covers everything that can wait until the next working day. For P1 incidents, the engineer on call must start working on the problem within 15 minutes, at any time of day or night. For P2 incidents the target is one hour during working hours.

While working on an incident, the engineer on call is the incident lead until they hand the role to someone else. The incident lead keeps a timeline in the incident channel, decides who works on what and sends an update to the status page every 30 minutes for P1 incidents. Fixing the problem comes first; finding the root cause can wait until the service is stable again.

Being on call is paid. Engineers receive an on-call bonus of 180 euros for every week they are on call, plus 60 euros for every night on which they are paged between 22:00 and 07:00. Anyone who is paged during a weekend gets a compensatory day off, to be taken within the following month.

After every P1 incident and every P2 incident that lasted more than two hours, the team writes a postmortem. Postmortems are blameless: they describe what happened and how the system allowed it to happen, never who made a mistake. The postmortem must be published within 5 working days of the incident and reviewed in the next weekly reliability meeting.

## Architecture

Most backend services are written in Go; data pipelines and machine learning services are written in Python. The main database is PostgreSQL, and services talk to each other through a message queue rather than calling each other directly whenever possible. Every service is listed in the internal service catalogue, called Atlas, together with its owning team, its on-call rotation and its dashboards.

Creating a new service requires an architecture decision record. The record is reviewed in the architecture forum, which meets every Thursday at 14:00. New services must expose health checks and metrics from the first day they run in production.

## Development Environment

Engineers can choose between macOS and Linux for development. The development environment is defined in code, and a new laptop can be set up with a single command called devbox setup, which installs the right versions of every tool. Secrets are never stored in code or in environment files: they are loaded at runtime from the company's secrets vault.
