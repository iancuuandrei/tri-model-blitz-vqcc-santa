# SPDX-License-Identifier: Apache-2.0
"""Serialize relative file names in the generator's ZIP manifests with POSIX separators."""
import ast,inspect
class PosixMembers(ast.NodeTransformer):
    def visit_Call(self,node):
        self.generic_visit(node)
        if (isinstance(node.func,ast.Name) and node.func.id=='str' and len(node.args)==1
                and isinstance(node.args[0],ast.Call) and isinstance(node.args[0].func,ast.Attribute)
                and node.args[0].func.attr=='relative_to'):
            return ast.copy_location(ast.Call(func=ast.Attribute(value=node.args[0],attr='as_posix',ctx=ast.Load()),args=[],keywords=[]),node)
        return node
