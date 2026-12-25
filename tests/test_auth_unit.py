"""Tests for login-derived identity (PRD A2)."""

import hashlib

import pytest

from auth import derive_owner_id, owner_id_from_identity, provider_name


def test_owner_id_is_sha256_of_issuer_and_subject():
    got = owner_id_from_identity("https://accounts.google.com", "12345")
    expect = hashlib.sha256(b"https://accounts.google.com|12345").hexdigest()
    assert got == expect
    assert len(got) == 64


def test_owner_id_is_stable_and_distinct():
    a = owner_id_from_identity("iss", "subA")
    b = owner_id_from_identity("iss", "subB")
    assert a == owner_id_from_identity("iss", "subA")  # stable
    assert a != b                                       # subject matters


def test_same_subject_different_issuer_differs():
    # Same subject under different issuers => different accounts (issuer matters).
    a = owner_id_from_identity("https://accounts.google.com", "x")
    b = owner_id_from_identity("https://other-issuer.example", "x")
    assert a != b


def test_owner_id_requires_both_parts():
    with pytest.raises(ValueError):
        owner_id_from_identity("", "sub")
    with pytest.raises(ValueError):
        owner_id_from_identity("iss", None)


def test_email_is_not_used_as_key():
    # The hash must not equal a hash of the email.
    oid = owner_id_from_identity("iss", "sub")
    assert oid != hashlib.sha256(b"user@example.com").hexdigest()


def test_derive_owner_id_from_mapping():
    user = {"iss": "https://accounts.google.com", "sub": "42", "email": "a@b.com"}
    assert derive_owner_id(user) == owner_id_from_identity("https://accounts.google.com", "42")


def test_derive_owner_id_missing_claims_returns_none():
    assert derive_owner_id({"email": "a@b.com"}) is None


def test_provider_name_from_issuer():
    assert provider_name({"iss": "https://accounts.google.com", "sub": "1"}) == "google"
    assert provider_name({"iss": "https://other.example", "sub": "1"}) == "oidc"
