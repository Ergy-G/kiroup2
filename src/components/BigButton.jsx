import React from 'react';

const BigButton = ({ onClick, children, color = 'bg-kid-primary', icon, className = '' }) => {
    return (
        <button
            onClick={onClick}
            className={`
        ${color} 
        text-white 
        font-bold 
        py-6 px-8 
        rounded-3xl 
        text-2xl 
        flex flex-col items-center justify-center 
        gap-4 
        btn-3d 
        transform hover:scale-105 
        w-full h-full
        min-h-[150px]
        ${className}
      `}
        >
            {icon && <div className="text-5xl mb-2">{icon}</div>}
            <span>{children}</span>
        </button>
    );
};

export default BigButton;
