// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Testing
@testable import CLI

@Test
func switchReaderTellsOffFromOnAndFromUnset() {
    let switches = EnvironmentSwitches([
        "A": "0", "B": "Off", "C": "NO", "D": "false", "E": "1", "F": "YES", "G": "", "H": "2",
    ])
    for name in ["A", "B", "C", "D"] {
        #expect(switches.isOff(name) && !switches.flag(name), "\(name)")
    }
    for name in ["E", "F"] {
        #expect(switches.flag(name) && !switches.isOff(name), "\(name)")
    }
    // Unset, empty and any other value are neither off nor on: the caller's default stands.
    for name in ["G", "H", "unset"] {
        #expect(!switches.isOff(name) && !switches.flag(name), "\(name)")
    }
    #expect(switches["G"] == "" && switches["unset"] == nil)
}

@Test
func switchReaderIgnoresValuesThatAreNotNumbers() {
    let switches = EnvironmentSwitches([
        "WHOLE": "12", "REAL": "0.25", "EXPONENT": "1e3", "SIGNED": "-3", "SPACED": " 1", "WORD": "abc", "EMPTY": "",
        "LIST": "0.5,abc,2", "COMMAS": ",",
    ])
    #expect(switches.int("WHOLE") == 12 && switches.float("WHOLE") == 12)
    #expect(switches.int("REAL") == nil && switches.float("REAL") == 0.25)
    #expect(switches.int("EXPONENT") == nil && switches.float("EXPONENT") == 1000)
    #expect(switches.int("SIGNED") == -3 && switches.float("SIGNED") == -3)
    for name in ["SPACED", "WORD", "EMPTY", "unset"] {
        #expect(switches.int(name) == nil && switches.float(name) == nil, "\(name)")
    }
    // A number outside the range is ignored like a value that is not a number.
    #expect(switches.int("WHOLE", in: 1...) == 12 && switches.int("WHOLE", in: 13...) == nil)
    #expect(switches.int("SIGNED", in: 0...) == nil && switches.float("SIGNED", in: 0...) == nil)
    #expect(switches.float("REAL", in: 0...) == 0.25 && switches.float("REAL", in: 0...0.2) == nil)
    #expect(switches.float("WORD", in: 0...) == nil && switches.int("unset", in: 0...) == nil)
    // A list keeps its numbers in order and drops the rest; an unset switch has no list.
    #expect(switches.floats("LIST") == [0.5, 2])
    #expect(switches.floats("COMMAS") == [] && switches.floats("EMPTY") == [])
    #expect(switches.floats("REAL") == [0.25] && switches.floats("unset") == nil)
}
