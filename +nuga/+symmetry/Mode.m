classdef Mode
    %MODE All copies of one irreducible piece of a space with a symmetry, from a nuga.symmetry.ModeDecomposition.
    %     Type              the numbers that commute with the group on one piece: 1, 2 or 4 for real, complex or quaternion
    %     Basis             D x m x d array. Basis(:, a, i) is the vector i of the copy a.
    %     Multiplicity      the number m of copies
    %     IrrepDimension    the real dimension d of the piece
    %     BlockSize         the number of rows of a block: m, or 2m for a quaternion mode
    %     Repetitions       how often an operator of the class repeats its block
    %
    %     block operator coordinates vector analysis coefficients blockOf projector realBases component
    %
    %   The vectors of the basis are orthonormal, and the group acts on i in the same way for every a. For complex and quaternion
    %   modes the vectors i come in groups v, Iv or v, Iv, Jv, Kv.
    %
    %   See also nuga.symmetry.ModeDecomposition, nuga.symmetry.Commutant.

    properties (SetAccess = private)
        Type = 1
        Basis = zeros(0, 0, 1)
    end

    properties (Dependent)
        Multiplicity
        IrrepDimension
        BlockSize
        Repetitions
    end

    methods
        function obj = Mode(type, basis)
            %MODE Mode(type, basis). Use nuga.symmetry.ModeDecomposition to create the modes of a group.
            if nargin == 0, return; end
            obj.Type = type;
            obj.Basis = basis;
        end

        function m = get.Multiplicity(obj), m = size(obj.Basis, 2); end
        function d = get.IrrepDimension(obj), d = size(obj.Basis, 3); end
        function s = get.BlockSize(obj), s = obj.Multiplicity * (1 + (obj.Type == 4)); end
        function r = get.Repetitions(obj), r = obj.IrrepDimension / obj.Type; end

        function c = component(obj)
            %COMPONENT The mode as a term of Theorem 1, a struct like those of nuga.symmetry.Commutant.
            names = {'real mode', 'complex mode', '', 'quaternionic mode'};
            c = nuga.symmetry.Commutant.component(names{obj.Type}, obj.Type, obj.IrrepDimension, obj.Multiplicity);
        end

        function U = analysis(obj)
            %ANALYSIS The matrices U{i} of the coordinates z = U{i} * x, one for each repetition.
            %   An operator of the class maps every z to B * z with the same block B. The coordinates are real for a real mode and
            %   complex otherwise.
            r = obj.Repetitions;
            U = cell(1, r);
            for i = 1:r
                E = permute(obj.Basis(:, :, (i - 1) * obj.Type + (1:obj.Type)), [2 1 3]);
                switch obj.Type
                    case 1, U{i} = E;
                    case 2, U{i} = complex(E(:, :, 1), E(:, :, 2));
                    otherwise   % x0 + x1 i + x2 j + x3 k is z1 + j z2 with z1 = x0 + x1 i and z2 = x2 - x3 i
                        U{i} = [complex(E(:, :, 1), E(:, :, 2)); complex(E(:, :, 3), -E(:, :, 4))];
                end
            end
        end

        function z = coordinates(obj, x)
            %COORDINATES The coordinates of a vector, one column for each repetition.
            U = obj.analysis();
            z = reshape(vertcat(U{:}) * x, [], numel(U));
        end

        function x = vector(obj, z)
            %VECTOR The part of a vector in this mode, from its coordinates.
            U = obj.analysis();
            x = real(vertcat(U{:})' * z(:));
        end

        function B = block(obj, A)
            %BLOCK The transfer block of the nearest operator of the class.
            %   It is real, complex, or complex with 2 x 2 quaternion parts.
            U = obj.analysis();
            B = 0;
            for i = 1:numel(U), B = B + U{i} * A * U{i}'; end
            B = B / (numel(U) * (1 + (obj.Type > 1)));
            if obj.Type == 4
                m = obj.Multiplicity; a = 1:m; b = m + a;
                B = obj.quaternionBlock(0.5 * (B(a, a) + conj(B(b, b))), 0.5 * (B(b, a) - conj(B(a, b))));
            end
        end

        function C = coefficients(obj, A)
            %COEFFICIENTS The matrix over R, C or H of the nearest operator of the class. The pages are the parts 1, i, j and k.
            B = obj.block(A); m = obj.Multiplicity;
            P = B(1:m, 1:m);
            switch obj.Type
                case 1, C = P;
                case 2, C = cat(3, real(P), imag(P));
                otherwise, Q = B(m + 1:end, 1:m); C = cat(3, real(P), imag(P), real(Q), -imag(Q));
            end
        end

        function B = blockOf(obj, C)
            %BLOCKOF The transfer block with the given matrix over R, C or H, the inverse of coefficients.
            switch obj.Type
                case 1, B = C;
                case 2, B = complex(C(:, :, 1), C(:, :, 2));
                otherwise, B = obj.quaternionBlock(complex(C(:, :, 1), C(:, :, 2)), complex(C(:, :, 3), -C(:, :, 4)));
            end
        end

        function A = operator(obj, B)
            %OPERATOR The operator on the whole space with this block, and zero on the other modes.
            U = obj.analysis();
            A = 0;
            for i = 1:numel(U), A = A + real(U{i}' * B * U{i}); end
        end

        function P = projector(obj)
            %PROJECTOR The orthogonal projection onto the mode.
            E = reshape(obj.Basis, size(obj.Basis, 1), []);
            P = E * E.';
        end

        function B = realBases(obj)
            %REALBASES The real basis of each repetition, a cell row.
            %   Operators of the class map its span to itself, and no smaller subspace exists.
            B = obj.analysis();
            for i = 1:numel(B)
                if obj.Type == 1, B{i} = B{i}.'; else, B{i} = [real(B{i}).', imag(B{i}).']; end
            end
        end
    end

    methods (Static, Hidden)
        function B = quaternionBlock(P, Q)
            %QUATERNIONBLOCK The complex matrix of P + j Q.
            B = [P, -conj(Q); Q, conj(P)];
        end
    end
end
