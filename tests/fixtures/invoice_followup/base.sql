-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
-- All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

PRAGMA foreign_keys = ON;
CREATE TABLE invoices (
    company TEXT NOT NULL,
    number INTEGER NOT NULL,
    billed TEXT NOT NULL,
    delivered TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    PRIMARY KEY (company, number)
);
CREATE TABLE lines (
    line_id INTEGER PRIMARY KEY,
    company TEXT NOT NULL,
    number INTEGER NOT NULL,
    FOREIGN KEY (company, number) REFERENCES invoices (company, number)
);
INSERT INTO invoices VALUES
    ('east', 1, 'A', 'A', 600),
    ('east', 2, 'A', 'A', 400),
    ('west', 3, 'B', 'B', 800);
INSERT INTO lines VALUES (1, 'east', 1), (2, 'east', 2), (3, 'west', 3);
