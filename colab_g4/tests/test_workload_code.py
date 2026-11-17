import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import workload_code as wc  # noqa: E402


class EditPrompt(unittest.TestCase):
    def test_prompt_carries_instruction_and_fenced_file(self):
        p = wc.build_edit_prompt("Add x", "a=1\n")
        self.assertIn("Instruction: Add x", p)
        self.assertIn("```python\na=1\n```", p)
        self.assertTrue(p.startswith("Edit the following Python file"))

    def test_long_context_text_decodes_first_n_tokens(self):
        self.assertEqual(wc.long_context_text(list(range(10)), lambda ids: ",".join(map(str, ids)), 3), "0,1,2")

    def test_long_prompt_starts_with_the_same_repo_context(self):
        a = wc.build_long_edit_prompt("CTX", "I1", "b1")
        b = wc.build_long_edit_prompt("CTX", "I2", "b2")
        n = len(wc.REPO_HEADER + "CTX")
        self.assertEqual(a[:n], b[:n])
        self.assertTrue(a.startswith(wc.REPO_HEADER))


if __name__ == "__main__":
    unittest.main()
