BNG3's BNGL grammar (RuleWorld/bng3, commit 744073e, cpp/parser/BNGLexer.g4 and BNGParser.g4), for the Python target.

One change: the lexer's FLOAT predicate (a bare "1." not followed by a letter) is written in C++ in BNG3; here it is the
same expression in Python, with the same truth table, so this parser tokenises exactly as BNG3's C++ parser does.
Note for BNG3: as written (&& binds tighter than ||) the predicate is true for every character, so "1.EGFR" lexes as
FLOAT "1." then STRING "EGFR", not as the comment intends. The intended test is: LA(1) is not a letter and not '_'.

Generated with antlr-ng 1.0.10 (npm; a TypeScript port of the ANTLR 4 tool, compatible with antlr4-python3-runtime 4.13):
  antlr-ng -Dlanguage=Python3 --generate-visitor true --generate-listener false -o ../bngl_antlr BNGLexer.g4 BNGParser.g4
